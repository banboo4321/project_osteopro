"""Meaningful guards for an untouched test cohort and uncertainty reporting."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from bmd_regression.data.splits import create_splits, validate_splits
from bmd_regression.evaluation.reporting import regression_metrics_with_ci
from bmd_regression.training.engine import evaluate_checkpoint


class ExperimentProtocolTests(unittest.TestCase):
    def test_389_patient_split_is_reproducible_complete_and_disjoint(self):
        manifest = pd.DataFrame({"patient_id": [str(i).zfill(10) for i in range(389)],
                                 "target": np.linspace(0.4, 1.5, 389)})
        config = {"validation": {"protocol": "train_val_test", "fraction": 0.15, "test_fraction": 0.15,
                                  "stratification_bins": 5, "seed": 42}}
        first = create_splits(manifest, config)
        second = create_splits(manifest.iloc[::-1], config)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first.split.value_counts().to_dict(), {"train": 272, "test": 59, "val": 58})
        validate_splits(manifest, first)
        for split in ["train", "val", "test"]:
            self.assertGreater(first.split.eq(split).sum(), 0)
        self.assertFalse(first.patient_id.duplicated().any())

    def test_constant_mean_baseline_has_undefined_correlation_and_reproducible_ci(self):
        true = np.arange(10, dtype=float)
        pred = np.full(10, 4.5)
        first = regression_metrics_with_ci(true, pred, n_bootstrap=100, seed=12)
        second = regression_metrics_with_ci(true, pred, n_bootstrap=100, seed=12)
        self.assertEqual(first, second)
        self.assertIsNone(first["pearson_r"])
        self.assertIsNone(first["confidence_intervals_95"]["pearson_r"]["lower"])
        self.assertEqual(first["confidence_intervals_95"]["pearson_r"]["valid_resamples"], 0)

    def test_test_is_rejected_before_completed_training(self):
        state = {"checkpoint_role": "best_validation_model", "config": {}}
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "checkpoints/best.pt"
            checkpoint.parent.mkdir()
            with patch("bmd_regression.training.engine.torch.load", return_value=state):
                with self.assertRaisesRegex(ValueError, "after completed training"):
                    evaluate_checkpoint(checkpoint, "unused", "unused", split="test")


if __name__ == "__main__":
    unittest.main()
