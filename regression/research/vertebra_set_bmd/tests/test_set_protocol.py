"""Mechanistic tests: no padding contamination, stable IDs, patient-level masks."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from vertebra_bmd.models import SetBlock, VertebralSetRegressor, subset_mask
from vertebra_bmd.reporting import metrics
from vertebra_bmd.data import development_partition


def fixture():
    config = {"model": {"channels": [16, 32, 64, 128], "stem_stride": [4, 2, 2],
                         "dimension": 128, "heads": 4, "layers": 2, "feedforward": 256, "dropout": .1}}
    scalers = {"raw_statistics_mean": [0., 1.], "raw_statistics_std": [1., 1.]}
    return config, scalers


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)
        self.config, self.scalers = fixture()

    def test_padding_token_contents_do_not_change_prediction(self):
        model = VertebralSetRegressor(self.config, self.scalers, "anatomical_subset").eval()
        tokens = torch.randn(2, 7, 128)
        valid = torch.tensor([[1, 0, 1, 0, 0, 0, 1], [0, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
        changed = tokens.clone()
        changed[~valid] = 100000
        with torch.no_grad():
            torch.testing.assert_close(model.fuse(tokens, valid), model.fuse(changed, valid), atol=0, rtol=0)

    def test_level_and_token_joint_permutation_preserves_relations(self):
        block = SetBlock(self.config["model"], True).eval()
        # A nonconstant bias prevents an incorrectly permuted identity table passing accidentally.
        with torch.no_grad():
            block.attention.relative.weight.normal_(0, .2)
        tokens = torch.randn(2, 7, 128)
        valid = torch.tensor([[1, 0, 1, 0, 0, 0, 1], [0, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
        levels = torch.arange(6, 13).expand(2, -1)
        order = torch.tensor([6, 2, 0, 5, 1, 4, 3])
        with torch.no_grad():
            original = block(tokens, valid, levels)
            permuted = block(tokens[:, order], valid[:, order], levels[:, order])
        torch.testing.assert_close(original[:, order], permuted, atol=5e-7, rtol=1e-5)

    def test_packed_patch_order_is_irrelevant(self):
        model = VertebralSetRegressor(self.config, self.scalers, "anatomical_subset").eval()
        images = torch.randn(7, 1, 16, 24, 24)
        statistics = torch.randn(7, 2)
        levels = torch.tensor([6, 9, 12, 7, 8, 10, 11])
        patients = torch.tensor([0, 0, 0, 1, 1, 1, 1])
        order = torch.randperm(7)
        with torch.no_grad():
            tokens, valid = model.encode(images, statistics, levels, patients, 2)
            tokens2, valid2 = model.encode(images[order], statistics[order], levels[order], patients[order], 2)
            torch.testing.assert_close(model.fuse(tokens, valid), model.fuse(tokens2, valid2))

    def test_subset_never_invents_levels_or_drops_below_three(self):
        valid = torch.tensor([[1, 0, 1, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        generator = torch.Generator().manual_seed(123)
        for _ in range(50):
            subset = subset_mask(valid, generator)
            self.assertTrue(bool((~subset | valid).all()))
            self.assertTrue(bool((subset.sum(1) >= 3).all()))
            self.assertTrue(torch.equal(subset[0], valid[0]))
            self.assertLess(int(subset[1].sum()), 7)

    def test_empty_patient_is_rejected(self):
        model = VertebralSetRegressor(self.config, self.scalers, "mean")
        with self.assertRaises(ValueError):
            model.fuse(torch.zeros(1, 7, 128), torch.zeros(1, 7, dtype=torch.bool))

    def test_predictive_r2_is_not_squared_correlation(self):
        result = metrics([1., 2., 3.], [2., 3., 4.])
        self.assertAlmostEqual(result["r2"], -.5)
        self.assertAlmostEqual(result["pearson_r"], 1.)

    def test_development_loader_rejects_test(self):
        with self.assertRaises(ValueError):
            development_partition(None, "test")


if __name__ == "__main__":
    unittest.main()
