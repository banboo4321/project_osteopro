"""Read-only construction of a traceable, conservative patient manifest.

Ambiguous image provenance and discordant reports exclude an entire patient.
No label is imputed, and numbers embedded in report text are never extracted.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_IMAGE_PATTERN = re.compile(
    r"^(?P<patient_id>\d+(?:\.0+)?)_(?P<vertebra>T(?:[1-9]|1[0-2]))(?:_patch)?\.npy$"
)
_ID_PATTERN = re.compile(r"^\d+(?:\.0+)?$")


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return bool(pd.isna(value))


def canonical_patient_id(value: Any) -> str:
    """Keep integral numeric IDs, remove Excel's .0, and pad to ten digits.

    IDs longer than ten digits remain intact. Fractional, negative, missing,
    Boolean, and nonnumeric IDs raise ValueError instead of being truncated.
    """
    if isinstance(value, (bool, np.bool_)) or _missing(value):
        raise ValueError(f"Patient ID must be a nonnegative integer: {value!r}")
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or not float(value).is_integer():
            raise ValueError(f"Patient ID must be a finite integer: {value!r}")
        text = str(int(value))
    else:
        text = str(value).strip()
    if not _ID_PATTERN.fullmatch(text):
        raise ValueError(f"Patient ID must contain digits and optional .0: {value!r}")
    return text.split(".", 1)[0].zfill(10)


def _absolute_path(value: Any, field: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        raise ValueError(f"{field} must be an absolute path: {path}")
    return path


def _strict_float(value: Any) -> float | None:
    if _missing(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _comparison_value(value: Any, column: str) -> tuple[str, str]:
    """Normalize benign cell formatting without merging conflicting reports."""
    if _missing(value):
        return ("missing", "")
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        return ("date", pd.Timestamp(value).isoformat())
    text = str(value).strip()
    if "日期" in column or "date" in column.lower():
        # Only normalize unambiguous year-first dates. Other text is preserved.
        if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[ T].*)?", text):
            try:
                return ("date", pd.Timestamp(text.replace("/", "-")).isoformat())
            except (ValueError, TypeError):
                pass
    try:
        number = Decimal(text)
        if number.is_finite():
            return ("number", str(number.normalize()))
    except InvalidOperation:
        pass
    return ("text", text)


def build_manifest(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return eligible patients and a JSON-serializable inclusion audit.

    Image duplication is checked across *all* recognized thoracic files before
    selecting configured vertebrae. A report conflict takes precedence over a
    missing target. Identical reports retain every source/Excel-row reference.
    """
    data = config["data"]
    root = _absolute_path(data["root"], "data.root")
    vertebrae = list(data["vertebrae"])
    if not vertebrae or len(set(vertebrae)) != len(vertebrae):
        raise ValueError("data.vertebrae must be a nonempty list of unique levels")
    if any(not re.fullmatch(r"T(?:[1-9]|1[0-2])", level) for level in vertebrae):
        raise ValueError("data.vertebrae must contain thoracic levels T1 through T12")
    minimum = int(data.get("minimum_vertebrae", 3))
    if not 1 <= minimum <= len(vertebrae):
        raise ValueError("minimum_vertebrae must be between 1 and the number of levels")
    id_column = data.get("id_column", "ID")
    target_column = data["target_column"]
    conflict_columns = list(dict.fromkeys([target_column, *data.get("conflict_columns", [])]))
    sheet_name = data.get("sheet_name", "腰椎骨密度")

    images: dict[str, list[dict[str, str]]] = defaultdict(list)
    labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    audit: dict[str, Any] = {
        "root": str(root),
        "target_column": target_column,
        "conflict_columns": conflict_columns,
        "vertebrae": vertebrae,
        "minimum_vertebrae": minimum,
        "excluded_patients": [],
        "flagged_labels": [],
        "invalid_label_rows": [],
        "unmatched_image_files": [],
        "duplicate_label_patients": [],
    }

    source_names: set[str] = set()
    for source in data["image_sources"]:
        name = str(source["name"])
        if name in source_names:
            raise ValueError(f"Duplicate image source name: {name}")
        source_names.add(name)
        directory = _absolute_path(source["directory"], f"image_sources.{name}.directory")
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
        for path in sorted(directory.rglob("*.npy")):
            match = _IMAGE_PATTERN.fullmatch(path.name)
            if match is None:
                audit["unmatched_image_files"].append(str(path))
                continue
            pid = canonical_patient_id(match.group("patient_id"))
            images[pid].append(
                {"source": name, "vertebra": match.group("vertebra"), "path": str(path)}
            )

    label_names: set[str] = set()
    for source in data["label_sources"]:
        name = str(source["name"])
        if name in label_names:
            raise ValueError(f"Duplicate label source name: {name}")
        label_names.add(name)
        file = _absolute_path(source["file"], f"label_sources.{name}.file")
        if not file.is_file():
            raise FileNotFoundError(f"Label file does not exist: {file}")
        table = pd.read_excel(file, sheet_name=sheet_name, dtype=object)
        required = [id_column, *conflict_columns]
        absent = [column for column in required if column not in table.columns]
        if absent:
            raise ValueError(f"Missing label columns in {file}: {absent}")
        for index, row in table.iterrows():
            provenance = {
                "name": name,
                "file": str(file),
                "sheet_name": sheet_name,
                "excel_row": int(index) + 2,
            }
            try:
                pid = canonical_patient_id(row[id_column])
            except ValueError as error:
                audit["invalid_label_rows"].append({**provenance, "reason": str(error)})
                continue
            flagged_cells = {
                str(column): str(value)
                for column, value in row.items()
                if isinstance(value, str)
                and ("推断" in value or "inferred" in value.lower())
            }
            if flagged_cells:
                audit["flagged_labels"].append(
                    {"patient_id": pid, **provenance, "cells": flagged_cells}
                )
            labels[pid].append(
                {
                    "provenance": provenance,
                    "target": _strict_float(row[target_column]),
                    "signature": {
                        column: _comparison_value(row[column], column)
                        for column in conflict_columns
                    },
                }
            )

    rows: list[dict[str, Any]] = []
    for pid in sorted(set(images) | set(labels)):
        image_records = images.get(pid, [])
        report_records = labels.get(pid, [])
        reasons: list[str] = []
        details: dict[str, Any] = {}
        image_sources = sorted({item["source"] for item in image_records})
        if len(image_sources) > 1:
            reasons.append("multiple_image_sources")
            details["image_sources"] = image_sources
        by_level: dict[str, list[dict[str, str]]] = defaultdict(list)
        for image in image_records:
            by_level[image["vertebra"]].append(image)
        duplicates = {level: [item["path"] for item in items] for level, items in by_level.items() if len(items) > 1}
        if duplicates:
            reasons.append("duplicate_vertebra_files")
            details["duplicate_vertebra_files"] = duplicates
        if not image_records:
            reasons.append("no_images")
        if not report_records:
            reasons.append("no_label")
        else:
            conflicting = [
                column
                for column in conflict_columns
                if len({record["signature"][column] for record in report_records}) > 1
            ]
            if conflicting:
                reasons.append("conflicting_labels")
                details["conflicting_columns"] = conflicting
            elif report_records[0]["target"] is None:
                reasons.append("missing_or_invalid_target")
            elif len(report_records) > 1:
                audit["duplicate_label_patients"].append(
                    {"patient_id": pid, "n_rows": len(report_records)}
                )
        available = [level for level in vertebrae if level in by_level]
        if len(available) < minimum:
            reasons.append("insufficient_vertebrae")
            details["available_vertebrae"] = available
        if reasons:
            audit["excluded_patients"].append(
                {
                    "patient_id": pid,
                    "reasons": reasons,
                    "label_sources": [record["provenance"] for record in report_records],
                    **details,
                }
            )
            continue
        rows.append(
            {
                "patient_id": pid,
                "target": float(report_records[0]["target"]),
                "image_source": image_sources[0],
                "label_sources": json.dumps(
                    [record["provenance"] for record in report_records], ensure_ascii=False
                ),
                **{
                    f"path_{level}": by_level[level][0]["path"] if level in by_level else ""
                    for level in vertebrae
                },
            }
        )
    columns = ["patient_id", "target", "image_source", "label_sources", *[f"path_{level}" for level in vertebrae]]
    manifest = pd.DataFrame(rows, columns=columns)
    reason_counts = Counter(
        reason for item in audit["excluded_patients"] for reason in item["reasons"]
    )
    audit["summary"] = {
        "image_patient_count": len(images),
        "label_patient_count": len(labels),
        "candidate_patient_count": len(set(images) | set(labels)),
        "eligible_patient_count": len(manifest),
        "excluded_patient_count": len(audit["excluded_patients"]),
        "recognized_image_file_count": sum(len(items) for items in images.values()),
        "flagged_label_row_count": len(audit["flagged_labels"]),
        "exclusion_reason_counts": dict(sorted(reason_counts.items())),
    }
    return manifest, audit
