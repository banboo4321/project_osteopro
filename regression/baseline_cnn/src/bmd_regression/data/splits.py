"""Deterministic patient-level holdout and cross-validation assignments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _manifest_ids(manifest: pd.DataFrame) -> set[str]:
    if "patient_id" not in manifest:
        raise ValueError("Manifest must contain patient_id")
    ids = manifest["patient_id"]
    if manifest.empty or ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        raise ValueError("Manifest must contain nonmissing patient IDs and at least one patient")
    if ids.astype(str).duplicated().any():
        raise ValueError("Manifest must contain exactly one row per patient")
    return set(ids.astype(str))


def create_splits(manifest: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Split the already-eligible manifest. Holdout uses fold=0.

    K-fold output contains one train/val assignment per patient per fold;
    a patient appears in validation exactly once across all folds.
    """
    ids = sorted(_manifest_ids(manifest))
    validation = config["validation"]
    seed = int(validation.get("seed", config.get("training", {}).get("seed", 42)))
    shuffled = np.asarray(ids, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    protocol = validation.get("protocol", "holdout")
    val_sets: list[set[str]]
    if protocol == "train_val_test":
        val_fraction = float(validation["fraction"])
        test_fraction = float(validation["test_fraction"])
        if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
            raise ValueError("Train/val/test fractions must be positive and sum to less than one")
        n_test = math.ceil(len(ids) * test_fraction)
        n_val = max(1, round(len(ids) * val_fraction))
        if len(ids) - n_test - n_val < 2:
            raise ValueError("Train/val/test requires at least two training patients")
        if "target" not in manifest:
            raise ValueError("Stratified train/val/test requires target values")
        targets = manifest.assign(patient_id=manifest.patient_id.astype(str)).set_index("patient_id").loc[ids, "target"]
        targets = pd.to_numeric(targets, errors="raise")
        if not np.isfinite(targets).all():
            raise ValueError("Stratification targets must be finite")
        strata = pd.qcut(targets, q=int(validation.get("stratification_bins", 5)), labels=False, duplicates="drop")
        if strata.isna().any() or strata.nunique() < 2:
            raise ValueError("BMD quantile stratification requires at least two distinct groups")
        remaining_ids, test_ids = train_test_split(ids, test_size=n_test, random_state=seed, stratify=strata)
        remaining_strata = strata.loc[remaining_ids]
        train_ids, val_ids = train_test_split(remaining_ids, test_size=n_val, random_state=seed + 1,
                                            stratify=remaining_strata)
        assignments = {pid: label for label, group in [("train", train_ids), ("val", val_ids), ("test", test_ids)] for pid in group}
        splits = pd.DataFrame([{"patient_id": pid, "split": assignments[pid], "fold": 0} for pid in ids])
        validate_splits(manifest, splits)
        return splits
    elif protocol == "holdout":
        fraction = float(validation.get("fraction", 0.2))
        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("validation.fraction must be strictly between zero and one")
        if len(ids) < 2:
            raise ValueError("Holdout requires at least two eligible patients")
        n_validation = max(1, min(len(ids) - 1, math.ceil(len(ids) * fraction)))
        val_sets = [set(shuffled[:n_validation])]
    elif protocol == "kfold":
        n_folds = int(validation.get("n_folds", 5))
        if not 2 <= n_folds <= len(ids):
            raise ValueError("validation.n_folds must be between two and the eligible patient count")
        val_sets = [set(part) for part in np.array_split(shuffled, n_folds)]
    else:
        raise ValueError(f"Unknown validation.protocol: {protocol}")
    records = [
        {"patient_id": pid, "split": "val" if pid in val_ids else "train", "fold": fold}
        for fold, val_ids in enumerate(val_sets)
        for pid in ids
    ]
    splits = pd.DataFrame(records, columns=["patient_id", "split", "fold"])
    validate_splits(manifest, splits)
    return splits


def validate_splits(manifest: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Raise on missing patients, leakage, duplicate assignments, or bad folds."""
    expected = _manifest_ids(manifest)
    required = {"patient_id", "split", "fold"}
    if not required.issubset(splits.columns):
        raise ValueError(f"Split table requires columns: {sorted(required)}")
    if splits.empty or splits[list(required)].isna().any().any():
        raise ValueError("Split table must be nonempty and contain no missing assignments")
    table = splits.copy()
    table["patient_id"] = table["patient_id"].astype(str)
    if not set(table["split"]).issubset({"train", "val", "test"}):
        raise ValueError("Split labels must be train, val or test")
    try:
        numeric_folds = pd.to_numeric(table["fold"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Folds must be nonnegative integers") from error
    if not np.isfinite(numeric_folds).all() or (numeric_folds < 0).any() or (numeric_folds % 1 != 0).any():
        raise ValueError("Folds must be nonnegative integers")
    table["fold"] = numeric_folds.astype(int)
    folds = sorted(table["fold"].unique())
    if folds != list(range(len(folds))):
        raise ValueError("Folds must be consecutively numbered from zero")
    for fold, group in table.groupby("fold", sort=True):
        if group["patient_id"].duplicated().any():
            raise ValueError(f"Fold {fold} has duplicate patient assignments or train/val leakage")
        present = set(group["patient_id"])
        if present != expected:
            raise ValueError(
                f"Fold {fold} does not cover the eligible manifest: missing={sorted(expected - present)}, unknown={sorted(present - expected)}"
            )
        train_ids = set(group.loc[group["split"] == "train", "patient_id"])
        val_ids = set(group.loc[group["split"] == "val", "patient_id"])
        if not train_ids or not val_ids or train_ids & val_ids:
            raise ValueError(f"Fold {fold} requires nonempty, disjoint train and val patients")
    if len(folds) > 1:
        if "test" in set(table["split"]):
            raise ValueError("The current cross-validation protocol has no test assignments")
        counts = table.loc[table["split"] == "val", "patient_id"].value_counts()
        if set(counts.index) != expected or not counts.eq(1).all():
            raise ValueError("Cross-validation requires every patient in validation exactly once")
