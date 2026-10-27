"""Controls that establish comparability rather than mirror implementation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from vertebra_bmd.models import VertebralSetRegressor
from vertebra_bmd.models_004 import ControlsRegressor, initialization_audit


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.cfg = {"experiment": {"seed": 42}, "model": {"channels": [16, 32, 64, 128],
            "stem_stride": [4, 2, 2], "dimension": 128, "heads": 4, "layers": 2,
            "feedforward": 256, "dropout": .1, "gated_attention_hidden": 64}}
        self.sc = {"raw_statistics_mean": [0., 1.], "raw_statistics_std": [1., 1.]}
        self.valid = torch.tensor([[1, 0, 1, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    def test_gap_matches_plain_weights_rng_and_initial_outputs(self):
        for seed in (42, 2026, 3407):
            self.cfg["experiment"]["seed"] = seed
            torch.manual_seed(seed)
            reference = VertebralSetRegressor(self.cfg, self.sc, "transformer").eval()
            rng = torch.get_rng_state()
            torch.manual_seed(seed)
            model = ControlsRegressor(self.cfg, self.sc, "gap_matched").eval()
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            initialization_audit(model, self.cfg, self.sc)
            tokens = torch.randn(2, 7, 128)
            with torch.no_grad():
                torch.testing.assert_close(model.fuse(tokens, self.valid), reference.fuse(tokens, self.valid), atol=0, rtol=0)
            model.fuse(tokens, self.valid).sum().backward()
            self.assertTrue(all(block.attention.relative.weight.grad.abs().sum() > 0 for block in model.blocks))

    def test_controls_share_reference_encoder_head_and_mean_warmup(self):
        for kind in ("mean_subset", "gated_mil"):
            torch.manual_seed(42)
            model = ControlsRegressor(self.cfg, self.sc, kind).eval()
            rng = torch.get_rng_state()
            initialization_audit(model, self.cfg, self.sc)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            torch.manual_seed(42)
            reference = VertebralSetRegressor(self.cfg, self.sc, "mean").eval()
            tokens = torch.randn(2, 7, 128)
            with torch.no_grad():
                torch.testing.assert_close(model.fuse(tokens, self.valid, True), reference.fuse(tokens, self.valid, True), atol=0, rtol=0)
            self.assertEqual(model.uses_subset_training, kind == "mean_subset")
            self.assertEqual(len(model.blocks), 0)

    def test_mil_padding_and_permutation_and_instance_gradients(self):
        torch.manual_seed(42)
        model = ControlsRegressor(self.cfg, self.sc, "gated_mil").eval()
        tokens = torch.randn(2, 7, 128, requires_grad=True)
        changed = tokens.detach().clone()
        changed[~self.valid] = 1e6
        order = torch.tensor([6, 2, 1, 0, 3, 5, 4])
        pred = model.fuse(tokens, self.valid)
        torch.testing.assert_close(pred, model.fuse(changed, self.valid), atol=0, rtol=0)
        torch.testing.assert_close(pred, model.fuse(tokens[:, order], self.valid[:, order]), atol=1e-6, rtol=1e-5)
        weights = model.attention_weights(tokens, self.valid)
        self.assertTrue((weights[~self.valid] == 0).all())
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        pred.sum().backward()
        self.assertTrue((tokens.grad[self.valid].abs().sum(-1) > 0).all())
        self.assertTrue((tokens.grad[~self.valid] == 0).all())
        with self.assertRaises(ValueError):
            model.fuse(tokens, torch.zeros_like(self.valid))


if __name__ == "__main__":
    unittest.main()
