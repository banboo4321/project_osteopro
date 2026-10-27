"""Frozen patient splits and packed real vertebrae; no synthetic missing volumes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import sha256


def load_frozen(config):
    folder = Path(config["data"]["preparation"])
    for filename, expected in (("manifest.csv", "manifest_sha256"), ("splits.csv", "splits_sha256")):
        if sha256(folder / filename) != config["data"][expected]:
            raise ValueError(f"Frozen data contract changed: {filename}")
    frame = pd.read_csv(folder / "manifest.csv", dtype={"patient_id": str}, keep_default_na=False,
                        float_precision="round_trip")
    splits = pd.read_csv(folder / "splits.csv", dtype={"patient_id": str}, keep_default_na=False)
    if frame.patient_id.duplicated().any() or splits.patient_id.duplicated().any():
        raise ValueError("One row per patient is required")
    if set(frame.patient_id) != set(splits.patient_id):
        raise ValueError("Manifest and split IDs differ")
    frame["target"] = pd.to_numeric(frame.target, errors="raise")
    if not np.isfinite(frame.target).all() or (frame.target <= 0).any():
        raise ValueError("Target must be positive finite BMD")
    if set(splits["split"]) != {"train", "val", "test"} or not (splits.fold == 0).all():
        raise ValueError("Expected the frozen experiment-001 patient split")
    merged = frame.merge(splits, on="patient_id", validate="one_to_one")
    columns = [f"path_T{level}" for level in config["data"]["levels"]]
    merged["n_levels"] = merged[columns].ne("").sum(axis=1)
    if (merged.n_levels < config["data"]["minimum_levels"]).any():
        raise ValueError("Cohort contains patients outside the registered coverage range")
    # Test metadata remain frozen; no test images or predictions are used here.
    return merged


def development_partition(frame, split):
    if split not in {"train", "val"}:
        raise ValueError("This development implementation deliberately forbids holdout evaluation")
    return frame.loc[frame["split"].eq(split)].reset_index(drop=True).copy()


def build_patch_statistics(frame, config, output):
    records = []
    shape = tuple(config["data"]["patch_shape"])
    for row in frame.loc[frame["split"].isin(["train", "val"])].to_dict("records"):
        for level in config["data"]["levels"]:
            path = row[f"path_T{level}"]
            if not path:
                continue
            values = np.load(path, allow_pickle=False, mmap_mode="r")
            if values.shape != shape or not np.issubdtype(values.dtype, np.floating):
                raise ValueError(f"Unexpected patch shape/dtype: {path}")
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite patch: {path}")
            # FP32 moments intentionally match the patch normalization in Dataset.
            mean, std = float(values.mean()), float(values.std())
            if std <= 0:
                raise ValueError(f"Constant patch: {path}")
            records.append({"patient_id": row["patient_id"], "split": row["split"], "level": level,
                            "mean": mean, "std": std, "minimum": float(values.min()),
                            "maximum": float(values.max()), "path": path, "sha256": sha256(path)})
    result = pd.DataFrame(records)
    result.to_csv(output, index=False)
    return result


def fit_scalers(frame, stats):
    train_ids = set(development_partition(frame, "train").patient_id)
    moments = stats.loc[stats.patient_id.isin(train_ids), ["mean", "std"]].to_numpy(dtype=np.float64)
    targets = development_partition(frame, "train").target.to_numpy(dtype=np.float64)
    return {"raw_statistics_mean": moments.mean(axis=0).tolist(),
            "raw_statistics_std": np.maximum(moments.std(axis=0), 1e-6).tolist(),
            "target_mean": float(targets.mean()), "target_std": float(targets.std()),
            "fitted_on": "272 frozen training patients only", "n_train": len(train_ids)}


class PatientSetDataset(Dataset):
    def __init__(self, frame, config, stats, training=False):
        self.rows = frame.to_dict("records")
        self.config = config["data"]
        self.training = training
        self.stats = {(str(row["patient_id"]), int(row["level"])): (row["mean"], row["std"])
                      for row in stats.to_dict("records")}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images, levels, moments = [], [], []
        flip = self.training and np.random.random() < self.config["flip_probability"]
        for level in self.config["levels"]:
            path = row[f"path_T{level}"]
            if not path:
                continue
            image = np.load(path, allow_pickle=False)
            if tuple(image.shape) != tuple(self.config["patch_shape"]):
                raise ValueError(f"Patch shape changed: {path}")
            mean, std = self.stats[(row["patient_id"], level)]
            image = (image.astype(np.float32, copy=False) - mean) / (std + self.config["normalization_epsilon"])
            if flip:
                image = np.flip(image, axis=-1)
            image = np.ascontiguousarray(image, dtype=np.float32)
            if not np.isfinite(image).all():
                raise ValueError(f"Nonfinite normalized patch: {path}")
            images.append(torch.from_numpy(image).unsqueeze(0))
            levels.append(level)
            moments.append([mean, std])
        return {"images": torch.stack(images), "levels": torch.tensor(levels, dtype=torch.long),
                "statistics": torch.tensor(moments, dtype=torch.float32), "patient_id": row["patient_id"],
                "target": float(row["target"]), "image_source": row["image_source"]}


def collate_patients(items):
    return {"images": torch.cat([item["images"] for item in items]),
            "levels": torch.cat([item["levels"] for item in items]),
            "statistics": torch.cat([item["statistics"] for item in items]),
            "patient_indices": torch.cat([torch.full((len(item["levels"]),), i, dtype=torch.long)
                                          for i, item in enumerate(items)]),
            "target": torch.tensor([item["target"] for item in items], dtype=torch.float32),
            "patient_id": [item["patient_id"] for item in items],
            "image_source": [item["image_source"] for item in items],
            "n_levels": [len(item["levels"]) for item in items]}
