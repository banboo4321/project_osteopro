"""Write traceable experiment outputs without overwriting an existing run."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def target_contract(config: dict) -> dict:
    """Identify label semantics and source files independently of model hyperparameters."""
    data = config["data"]
    keys = ["root", "image_sources", "label_sources", "id_column", "sheet_name",
            "target_column", "target_unit", "patch_shape", "conflict_columns"]
    return {key: data[key] for key in keys}


def preparation_record(config: dict, manifest: Path, splits: Path) -> dict:
    return {
        "target_contract": target_contract(config),
        "split_contract": config["validation"],
        "manifest_sha256": file_sha256(manifest),
        "splits_sha256": file_sha256(splits),
        "label_file_sha256": {
            source["file"]: file_sha256(Path(source["file"]))
            for source in config["data"]["label_sources"]
        },
        "scope": "CSV and label-source hashes; image voxel content is not hashed.",
    }


def run_directory(config: dict, fold: int, name: str | None = None) -> Path:
    name = name or f"seed{config['training']['seed']}_fold{fold}_{timestamp()}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
        raise ValueError("Run name must be a plain filename")
    experiment = config["experiment"]["name"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", experiment) or experiment in {".", ".."}:
        raise ValueError("Experiment name must be a plain filename")
    directory = Path(config["output"]["root"]) / experiment / name
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints").mkdir()
    return directory


def experiment_logger(directory: Path) -> logging.Logger:
    logger = logging.getLogger(f"bmd.{directory}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for old in logger.handlers[:]:
        old.close()
        logger.removeHandler(old)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in [logging.FileHandler(directory / "train.log", encoding="utf-8"), logging.StreamHandler()]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def environment_record(project: Path) -> dict:
    names = ["torch", "numpy", "pandas", "scikit-learn", "openpyxl", "PyYAML", "matplotlib"]
    versions = {name: importlib.metadata.version(name) for name in names}
    source = {
        str(path.relative_to(project)): file_sha256(path)
        for path in sorted((project / "src").rglob("*.py"))
    }
    return {
        "python": sys.version,
        "executable": sys.executable,
        "packages": versions,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "source_sha256": source,
    }
