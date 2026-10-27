"""Small CPU checks for the baseline architecture and reported metrics."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from bmd_regression.evaluation.metrics import regression_metrics
from bmd_regression.evaluation.plots import plot_regression
from bmd_regression.models import ResidualBlock3D, StackedResNet3D, build_model


class ModelTests(unittest.TestCase):
    def test_version3_forward_and_structure(self):
        model = build_model({"model": {
            "in_channels": 2, "stem_channels": 32, "stem_stride": [4, 2, 2],
            "stage_channels": [64, 128, 256], "stage_blocks": [2, 2, 2],
            "stage_strides": [2, 2, 2], "head_features": 64, "dropout": 0.3,
        }}).eval()
        with torch.no_grad():
            output = model(torch.randn(2, 2, 16, 24, 24))
        self.assertEqual(tuple(output.shape), (2, 1))
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(model.stem[0].stride, (4, 2, 2))
        self.assertEqual(sum(isinstance(module, ResidualBlock3D) for module in model.modules()), 6)
        self.assertEqual([stage[0].conv1.out_channels for stage in model.stages], [64, 128, 256])
        self.assertFalse(any(isinstance(module, (nn.MultiheadAttention, nn.Transformer)) for module in model.modules()))

    def test_version2_forward_and_structure(self):
        model = StackedResNet3D(
            stem_stride=[3, 2, 2], stage_channels=[32, 64, 128, 256],
            stage_blocks=[2, 2, 2, 2], stage_strides=[1, 2, 2, 2],
        ).eval()
        with torch.no_grad():
            output = model(torch.randn(1, 2, 18, 24, 24))
        self.assertEqual(tuple(output.shape), (1, 1))
        self.assertEqual(sum(isinstance(module, ResidualBlock3D) for module in model.modules()), 8)
        self.assertIsInstance(model.stages[0][0].shortcut, nn.Identity)
        self.assertEqual(model.stem[0].stride, (3, 2, 2))

    def test_bad_configuration_and_shape(self):
        with self.assertRaises(ValueError):
            StackedResNet3D(stage_blocks=[2])
        with self.assertRaises(ValueError):
            StackedResNet3D(dropout=1.0)
        with self.assertRaises(ValueError):
            StackedResNet3D()(torch.zeros(1, 1, 4, 4, 4))


class MetricTests(unittest.TestCase):
    def test_predictive_r2_is_not_squared_correlation(self):
        metrics = regression_metrics([1, 2, 3], [2, 4, 6])
        self.assertAlmostEqual(metrics["r2"], -6.0)
        self.assertAlmostEqual(metrics["pearson_r"], 1.0)
        self.assertAlmostEqual(metrics["mae"], 2.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(14 / 3))
        json.dumps(metrics, allow_nan=False)

    def test_undefined_metrics(self):
        for targets, predictions in [([1], [2]), ([1, 1], [1, 1]), ([1, 1], [2, 3])]:
            with self.subTest(targets=targets, predictions=predictions):
                metrics = regression_metrics(targets, predictions)
                self.assertIsNone(metrics["r2"])
                self.assertIsNone(metrics["pearson_r"])
                json.dumps(metrics, allow_nan=False)
        metrics = regression_metrics([1, 2, 3], [2, 2, 2])
        self.assertAlmostEqual(metrics["r2"], 0.0)
        self.assertIsNone(metrics["pearson_r"])

    def test_invalid_inputs_are_rejected(self):
        cases = [([], []), ([1], [1, 2]), ([np.nan], [1]),
                 ([1], [np.inf]), ([[1], [2]], [1, 2]), (["invalid"], [1])]
        for targets, predictions in cases:
            with self.subTest(targets=targets, predictions=predictions):
                with self.assertRaises(ValueError):
                    regression_metrics(targets, predictions)

    def test_figures_are_saved(self):
        predictions = pd.DataFrame({
            "patient_id": ["a", "b", "c"], "y_true": [0.8, 1.0, 1.2],
            "y_pred": [0.9, 0.95, 1.1],
        })
        with tempfile.TemporaryDirectory() as directory:
            outputs = plot_regression(predictions, Path(directory))
            self.assertEqual(set(outputs), {"scatter", "residuals", "bland_altman"})
            for path in outputs.values():
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
