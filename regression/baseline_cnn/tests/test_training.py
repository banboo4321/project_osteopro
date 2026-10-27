"""Synthetic-only tests for weighted loss, frozen cohorts, and exact resumption."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from bmd_regression.config import load_config
from bmd_regression.training.engine import evaluate_checkpoint, fit, predict, train_epoch
from bmd_regression.utils.artifacts import file_sha256, preparation_record, write_json


class TinyCohort(Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {
            "image": torch.zeros(2, 4, 4, 4), "target": torch.tensor([float(index + 1)]),
            "patient_id": str(index), "valid_mask": torch.tensor([True]),
        }


class ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(1))

    def forward(self, image):
        return self.value.expand(image.shape[0], 1)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        project = Path(__file__).resolve().parents[1]
        self.config = load_config(project / "configs/baseline_t6_t12.yaml")
        data = self.config["data"]
        data.update({"root": str(self.root), "vertebrae": ["T10", "T11", "T12"],
                     "minimum_vertebrae": 3, "patch_shape": [4, 8, 8],
                     "image_sources": [{"name": "synthetic", "directory": str(self.root)}],
                     "label_sources": [{"name": "synthetic", "file": str(self.root / "labels.xlsx")}]})
        pd.DataFrame({"ID": ["synthetic"]}).to_excel(self.root / "labels.xlsx", index=False)
        self.config["model"].update({"stem_channels": 4, "stem_stride": [1, 1, 1],
                                     "stage_channels": [4], "stage_blocks": [1],
                                     "stage_strides": [1], "head_features": 4, "dropout": 0.2})
        self.config["training"].update({"device": "cpu", "epochs": 2, "batch_size": 2,
                                        "num_workers": 0, "amp": False, "learning_rate": 0.001})
        self.config["output"]["root"] = str(self.root / "runs")
        rows = []
        for index in range(6):
            patient = str(index + 1).zfill(10)
            row = {"patient_id": patient, "target": 0.5 + index * 0.1}
            for level in data["vertebrae"]:
                path = self.root / f"{patient}_{level}_patch.npy"
                np.save(path, np.arange(256, dtype=np.float32).reshape(4, 8, 8) + index)
                row[f"path_{level}"] = str(path)
            rows.append(row)
        self.manifest = self.root / "manifest.csv"
        self.splits = self.root / "splits.csv"
        pd.DataFrame(rows).to_csv(self.manifest, index=False)
        pd.DataFrame({"patient_id": [row["patient_id"] for row in rows],
                      "split": ["train"] * 4 + ["val"] * 2, "fold": [0] * 6}).to_csv(
            self.splits, index=False
        )
        write_json(self.root / "preparation.json", preparation_record(
            self.config, self.manifest, self.splits
        ))
        self.plot_patch = patch("bmd_regression.training.engine.plot_regression", return_value={})
        self.plot_patch.start()

    def tearDown(self):
        self.plot_patch.stop()
        self.temporary.cleanup()

    def test_losses_weight_the_last_short_batch_by_patients(self):
        loader = DataLoader(TinyCohort(), batch_size=2, shuffle=False)
        model = ScalarModel()
        loss, frame = predict(model, loader, nn.MSELoss(), torch.device("cpu"), False)
        self.assertAlmostEqual(loss, 14 / 3, places=6)
        self.assertEqual(len(frame), 3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        train_loss = train_epoch(model, loader, optimizer, nn.MSELoss(), scaler,
                                 torch.device("cpu"), False, None)
        self.assertAlmostEqual(train_loss, 14 / 3, places=6)

    def test_resume_matches_uninterrupted_training_and_repairs_derived_outputs(self):
        full = fit(self.config, self.manifest, self.splits, run_name="full")
        partial = fit(self.config, self.manifest, self.splits, run_name="resumed", stop_after_epoch=1)
        (partial / "checkpoints/best.pt").write_bytes(b"interrupted derived write")
        (partial / "history.csv").write_text("broken\n", encoding="utf-8")
        resumed = fit(self.config, self.manifest, self.splits,
                      resume=partial / "checkpoints/last.pt")
        self.assertEqual(partial, resumed)
        first = torch.load(full / "checkpoints/last.pt", weights_only=False)
        second = torch.load(resumed / "checkpoints/last.pt", weights_only=False)
        for name in first["model"]:
            torch.testing.assert_close(first["model"][name], second["model"][name], rtol=0, atol=0)
        self.assertEqual(first["history"], second["history"])
        self.assertEqual(len(pd.read_csv(resumed / "history.csv")), 2)
        best = torch.load(resumed / "checkpoints/best.pt", weights_only=False)
        self.assertEqual(best["epoch"], second["best_epoch"])
        self.assertEqual(file_sha256(resumed / "manifest.csv"), file_sha256(self.manifest))

    def test_resume_rejects_changed_configuration(self):
        run = fit(self.config, self.manifest, self.splits, run_name="original", stop_after_epoch=1)
        changed = copy.deepcopy(self.config)
        changed["training"]["learning_rate"] *= 2
        with self.assertRaisesRegex(ValueError, "Resume configuration"):
            fit(changed, self.manifest, self.splits, resume=run / "checkpoints/last.pt")

    def test_evaluation_rejects_wrong_fold(self):
        run = fit(self.config, self.manifest, self.splits, run_name="fold_guard", stop_after_epoch=1)
        with self.assertRaisesRegex(ValueError, "original frozen cohort and fold"):
            evaluate_checkpoint(run / "checkpoints/best.pt", self.manifest, self.splits, fold=1)

    def test_frozen_target_contract_is_required(self):
        changed = copy.deepcopy(self.config)
        changed["data"]["target_column"] = "L1 T"
        with self.assertRaisesRegex(ValueError, "target semantics"):
            fit(changed, self.manifest, self.splits, run_name="bad_target")
        self.manifest.write_text(self.manifest.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen cohort was modified"):
            fit(self.config, self.manifest, self.splits, run_name="bad_manifest")

    def test_split_configuration_cannot_silently_change(self):
        changed = copy.deepcopy(self.config)
        changed["validation"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "Frozen split configuration"):
            fit(changed, self.manifest, self.splits, run_name="bad_split_config")

    def test_completed_checkpoint_can_finalize_without_more_training(self):
        config = copy.deepcopy(self.config)
        config["training"]["epochs"] = 1
        run = fit(config, self.manifest, self.splits, run_name="completed")
        checkpoint = run / "checkpoints/last.pt"
        digest = file_sha256(checkpoint)
        (run / "status.json").unlink()
        with patch("bmd_regression.training.engine.train_epoch", side_effect=AssertionError("No retraining")):
            returned = fit(config, self.manifest, self.splits, resume=checkpoint)
        self.assertEqual(run, returned)
        self.assertTrue((run / "status.json").exists())
        self.assertEqual(digest, file_sha256(checkpoint))


if __name__ == "__main__":
    unittest.main()
