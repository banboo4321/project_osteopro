"""Legacy-compatible depth stacking with explicit shape and value checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class VertebraDataset(Dataset):
    """Return one patient per item; missing patches are normalized-space zeros.

    The position channel retains its constant value for missing vertebrae, as
    in version 3.4. valid_mask is metadata; this dataset does not imply that
    the CNN uses the mask. Validation never draws augmentation randomness.
    """

    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool):
        self.frame = frame.reset_index(drop=True).copy()
        self.data = config["data"]
        self.training = bool(training)
        self.vertebrae = list(self.data["vertebrae"])
        if not self.vertebrae or len(set(self.vertebrae)) != len(self.vertebrae):
            raise ValueError("data.vertebrae must be a nonempty list of unique levels")
        self.minimum_vertebrae = int(self.data.get("minimum_vertebrae", 3))
        if not 1 <= self.minimum_vertebrae <= len(self.vertebrae):
            raise ValueError("minimum_vertebrae must be between 1 and the number of configured levels")
        self.patch_shape = tuple(int(value) for value in self.data.get("patch_shape", [96, 128, 128]))
        if len(self.patch_shape) != 3 or any(value <= 0 for value in self.patch_shape):
            raise ValueError("data.patch_shape must contain three positive integers")
        normalization = self.data.get("normalization", {"mode": "per_patch_zscore", "epsilon": 1e-6})
        self.normalization = normalization.get("mode", "per_patch_zscore")
        if self.normalization != "per_patch_zscore":
            raise ValueError("Only the legacy per_patch_zscore normalization is implemented")
        self.epsilon = float(normalization.get("epsilon", 1e-6))
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("normalization.epsilon must be positive and finite")
        self.position_encoding = self.data.get("position_encoding", "fraction")
        if self.position_encoding not in {"fraction", "tenths"}:
            raise ValueError("position_encoding must be fraction or tenths")
        self.flip_probability = float(self.data.get("training_flip_probability", 0.5))
        if not np.isfinite(self.flip_probability) or not 0 <= self.flip_probability <= 1:
            raise ValueError("training_flip_probability must be between zero and one")
        required = ["patient_id", "target", *[f"path_{level}" for level in self.vertebrae]]
        absent = [column for column in required if column not in self.frame.columns]
        if absent:
            raise ValueError(f"Manifest is missing columns: {absent}")
        ids = self.frame["patient_id"].astype(str).str.strip()
        if self.frame["patient_id"].isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError("Dataset requires one nonmissing row per patient_id")
        # A saved manifest may have been prepared for a different vertebral
        # range or threshold. Revalidate eligibility without dropping rows.
        for _, row in self.frame.iterrows():
            pid = str(row["patient_id"])
            available = sum(
                pd.notna(row[f"path_{level}"]) and bool(str(row[f"path_{level}"]).strip())
                for level in self.vertebrae
            )
            if available < self.minimum_vertebrae:
                raise ValueError(
                    f"Patient {pid}: has {available} configured vertebrae, but minimum_vertebrae={self.minimum_vertebrae}"
                )
            if isinstance(row["target"], (bool, np.bool_)):
                raise ValueError(f"Patient {pid}: target must be a finite number")
            try:
                target = float(row["target"])
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Patient {pid}: target is not a number") from error
            with np.errstate(over="ignore", invalid="ignore"):
                if not np.isfinite(target) or not np.isfinite(np.float32(target)):
                    raise ValueError(f"Patient {pid}: target must be finite in float32")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        pid = str(row["patient_id"])
        patches: list[np.ndarray] = []
        positions: list[np.ndarray] = []
        valid: list[bool] = []
        n_levels = len(self.vertebrae)
        for level_index, level in enumerate(self.vertebrae):
            path = row[f"path_{level}"]
            is_present = pd.notna(path) and bool(str(path).strip())
            if is_present:
                patch = np.load(str(path), allow_pickle=False)
                if patch.shape != self.patch_shape:
                    raise ValueError(
                        f"Patient {pid}, {level}: expected shape {self.patch_shape}, got {patch.shape} ({path})"
                    )
                if not np.issubdtype(patch.dtype, np.number) or np.issubdtype(patch.dtype, np.complexfloating):
                    raise TypeError(f"Patient {pid}, {level}: expected real numeric dtype, got {patch.dtype} ({path})")
                if not np.isfinite(patch).all():
                    raise ValueError(f"Patient {pid}, {level}: patch contains nonfinite values ({path})")
                patch = patch.astype(np.float32, copy=False)
                if not np.isfinite(patch).all():
                    raise ValueError(f"Patient {pid}, {level}: values overflow float32 ({path})")
                patch = (patch - patch.mean()) / (patch.std() + self.epsilon)
                if not np.isfinite(patch).all():
                    raise ValueError(f"Patient {pid}, {level}: normalization produced nonfinite values ({path})")
            else:
                patch = np.zeros(self.patch_shape, dtype=np.float32)
            position = (level_index + 1) / n_levels if self.position_encoding == "fraction" else (level_index + 1) * 0.1
            patches.append(patch)
            positions.append(np.full(self.patch_shape, position, dtype=np.float32))
            valid.append(bool(is_present))
        image_stack = np.concatenate(patches, axis=0)
        position_stack = np.concatenate(positions, axis=0)
        if self.training and self.flip_probability > 0 and np.random.random() < self.flip_probability:
            image_stack = np.flip(image_stack, axis=-1).copy()
            position_stack = np.flip(position_stack, axis=-1).copy()
        image = np.ascontiguousarray(np.stack([image_stack, position_stack], axis=0), dtype=np.float32)
        try:
            target = float(row["target"])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Patient {pid}: target is not a number") from error
        if not np.isfinite(target) or not np.isfinite(np.float32(target)):
            raise ValueError(f"Patient {pid}: target must be finite in float32")
        return {
            "image": torch.from_numpy(image),
            "target": torch.tensor([target], dtype=torch.float32),
            "patient_id": pid,
            "valid_mask": torch.tensor(valid, dtype=torch.bool),
        }
