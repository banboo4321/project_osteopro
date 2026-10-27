"""Shared 3D encoding and small, masked, anatomy-aware set regression."""
from __future__ import annotations

import math

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.main = nn.Sequential(nn.Conv3d(incoming, outgoing, 3, stride, 1, bias=False),
                                  nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True),
                                  nn.Conv3d(outgoing, outgoing, 3, 1, 1, bias=False),
                                  nn.GroupNorm(8, outgoing))
        self.shortcut = nn.Identity() if incoming == outgoing and stride == 1 else nn.Sequential(
            nn.Conv3d(incoming, outgoing, 1, stride, bias=False), nn.GroupNorm(8, outgoing))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.main(x) + self.shortcut(x))


class SharedEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config["channels"]
        self.stem = nn.Sequential(nn.Conv3d(1, channels[0], 3, tuple(config["stem_stride"]), 1, bias=False),
                                  nn.GroupNorm(8, channels[0]), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(ResidualBlock(channels[0], channels[0]),
                                    *[ResidualBlock(a, b, 2) for a, b in zip(channels[:-1], channels[1:])],
                                    nn.AdaptiveAvgPool3d(1), nn.Flatten())

    def forward(self, images):
        return self.blocks(self.stem(images))


class SetAttention(nn.Module):
    def __init__(self, dimension, heads, dropout, anatomical_bias):
        super().__init__()
        if dimension % heads:
            raise ValueError("Dimension must be divisible by head count")
        self.heads, self.head_size = heads, dimension // heads
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.projection = nn.Linear(dimension, dimension)
        self.dropout = nn.Dropout(dropout)
        self.relative = nn.Embedding(13, heads) if anatomical_bias else None
        if self.relative is not None:
            nn.init.zeros_(self.relative.weight)

    def forward(self, tokens, valid, levels):
        batch, count, dimension = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, count, 3, self.heads, self.head_size)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query.float() @ key.float().transpose(-1, -2)) / math.sqrt(self.head_size)
        if self.relative is not None:
            differences = levels[:, :, None] - levels[:, None, :] + 6
            scores = scores + self.relative(differences).permute(0, 3, 1, 2).float()
        scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        weights = self.dropout(scores.softmax(dim=-1)).to(value.dtype)
        result = (weights @ value).transpose(1, 2).reshape(batch, count, dimension)
        return self.projection(result).masked_fill(~valid[:, :, None], 0)


class SetBlock(nn.Module):
    def __init__(self, config, anatomical_bias):
        super().__init__()
        dimension, dropout = config["dimension"], config["dropout"]
        self.norm1, self.norm2 = nn.LayerNorm(dimension), nn.LayerNorm(dimension)
        self.attention = SetAttention(dimension, config["heads"], dropout, anatomical_bias)
        self.ffn = nn.Sequential(nn.Linear(dimension, config["feedforward"]), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(config["feedforward"], dimension),
                                 nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, valid, levels):
        tokens = (tokens + self.dropout(self.attention(self.norm1(tokens), valid, levels)))
        tokens = tokens.masked_fill(~valid[:, :, None], 0)
        return (tokens + self.ffn(self.norm2(tokens))).masked_fill(~valid[:, :, None], 0)


class VertebralSetRegressor(nn.Module):
    def __init__(self, config, scalers, variant):
        super().__init__()
        if variant not in {"mean", "transformer", "anatomical_subset", "anatomical", "subset"}:
            raise ValueError(f"Unknown variant {variant}")
        self.variant = variant
        model = config["model"]
        dimension = model["dimension"]
        self.encoder = SharedEncoder(model)
        self.register_buffer("statistics_mean", torch.tensor(scalers["raw_statistics_mean"], dtype=torch.float32))
        self.register_buffer("statistics_std", torch.tensor(scalers["raw_statistics_std"], dtype=torch.float32))
        self.projection = nn.Linear(model["channels"][-1] + 2, dimension)
        self.level_embedding = nn.Embedding(7, dimension)
        nn.init.normal_(self.level_embedding.weight, std=0.02)
        self.head = nn.Sequential(nn.Linear(dimension, 64), nn.ReLU(), nn.Dropout(model["dropout"]), nn.Linear(64, 1))
        # Shared modules are initialized before any variant-specific modules.
        self.blocks = nn.ModuleList([] if variant == "mean" else
                                    [SetBlock(model, variant in {"anatomical", "anatomical_subset"})
                                     for _ in range(model["layers"])])

    def encode(self, images, statistics, levels, patient_indices, n_patients):
        # Only existing volumes enter GroupNorm/CNN. Missing slots are token padding.
        features = self.encoder(images)
        statistics = (statistics.float() - self.statistics_mean) / self.statistics_std
        packed = self.projection(torch.cat([features.float(), statistics], dim=-1))
        packed = packed + self.level_embedding(levels - 6)
        tokens = packed.new_zeros((n_patients, 7, packed.shape[-1]))
        valid = torch.zeros((n_patients, 7), device=packed.device, dtype=torch.bool)
        tokens[patient_indices, levels - 6] = packed
        valid[patient_indices, levels - 6] = True
        return tokens, valid

    def fuse(self, tokens, valid, warmup=False):
        if valid.ndim != 2 or not valid.any(dim=1).all():
            raise ValueError("Every patient must have at least one valid vertebra")
        tokens = tokens.masked_fill(~valid[:, :, None], 0)
        levels = torch.arange(6, 13, device=tokens.device).expand(len(tokens), -1)
        if not warmup:
            for block in self.blocks:
                tokens = block(tokens, valid, levels)
        pooled = tokens.sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return self.head(pooled).squeeze(-1)


def subset_mask(valid, generator, minimum=3):
    selected = valid.detach().cpu().clone()
    for index, row in enumerate(selected):
        positions = row.nonzero(as_tuple=False).flatten()
        if len(positions) <= minimum:
            continue
        count = int(torch.randint(minimum, len(positions), (1,), generator=generator).item())
        keep = positions[torch.randperm(len(positions), generator=generator)[:count]]
        selected[index] = False
        selected[index, keep] = True
    return selected.to(valid.device)
