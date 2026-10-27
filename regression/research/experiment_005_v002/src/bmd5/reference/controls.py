"""Explicit experiment-004 controls; original model definitions remain unchanged."""
import hashlib

import torch
from torch import nn

from .models import VertebralSetRegressor


class ControlsRegressor(VertebralSetRegressor):
    def __init__(self, config, scalers, variant):
        if variant not in {"gap_matched", "mean_subset", "gated_mil"}:
            raise ValueError(f"Unregistered experiment-004 variant: {variant}")
        super().__init__(config, scalers, "transformer" if variant == "gap_matched" else "mean")
        self.variant = variant
        self.uses_subset_training = variant == "mean_subset"
        if variant == "gap_matched":
            for block in self.blocks:
                # Supplying zero weights avoids Embedding's random reset. Every
                # shared tensor AND the construction RNG stream match plain attention.
                block.attention.relative = nn.Embedding(13, config["model"]["heads"],
                                                       _weight=torch.zeros(13, config["model"]["heads"]))
        if variant == "gated_mil":
            d = config["model"]["dimension"]
            hidden = config["model"]["gated_attention_hidden"]
            self.gate_v, self.gate_u = nn.Linear(d, hidden), nn.Linear(d, hidden)
            self.gate_w = nn.Linear(hidden, 1, bias=False)

    def attention_weights(self, tokens, valid):
        if not valid.any(dim=1).all():
            raise ValueError("Every patient must have actual vertebrae")
        clean = tokens.masked_fill(~valid[..., None], 0)
        score = self.gate_w(torch.tanh(self.gate_v(clean)) * torch.sigmoid(self.gate_u(clean))).squeeze(-1)
        return score.float().masked_fill(~valid, -torch.inf).softmax(dim=1)

    def fuse(self, tokens, valid, warmup=False):
        if self.variant != "gated_mil" or warmup:
            return super().fuse(tokens, valid, warmup)
        weights = self.attention_weights(tokens, valid)
        clean = tokens.masked_fill(~valid[..., None], 0)
        pooled = (weights.to(clean.dtype)[..., None] * clean).sum(dim=1)
        return self.head(pooled).squeeze(-1)


def initialization_audit(model, config, scalers):
    """Reconstruct only a CPU reference, restoring RNG state on return."""
    kind = "transformer" if model.variant == "gap_matched" else "mean"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["experiment"]["seed"])
        reference = VertebralSetRegressor(config, scalers, kind)
    own = model.state_dict()
    digest = hashlib.sha256()
    for name, expected in sorted(reference.state_dict().items()):
        if not torch.equal(own[name].detach().cpu(), expected):
            raise ValueError(f"Reference initialization differs: {name}")
        digest.update(name.encode())
        digest.update(expected.numpy().tobytes())
    if model.variant == "gap_matched":
        assert all(torch.count_nonzero(block.attention.relative.weight) == 0 for block in model.blocks)
    return {"variant": model.variant, "reference_variant": kind, "seed": config["experiment"]["seed"],
            "all_reference_tensors_identical": True, "reference_state_sha256": digest.hexdigest(),
            "zero_gap_bias": model.variant == "gap_matched", "cpu_rng_restored": True}
