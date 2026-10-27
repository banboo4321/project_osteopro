"""Configurable 3D ResNet matching the earlier stacked-vertebra baselines.

The data module supplies an intensity channel and a fixed vertebral-position
channel. Missingness metadata is used for auditing only, not by this model.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return value


class ResidualBlock3D(nn.Module):
    """Two 3D convolutions with the original BatchNorm residual shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False,
                ),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class StackedResNet3D(nn.Module):
    """Regress one BMD value from a two-channel stacked 3D patient volume.

    Defaults reproduce the version 3.4 architecture. The version 2.9
    architecture uses ``stem_stride=(3, 2, 2)``, ``stage_channels=(32, 64,
    128, 256)``, ``stage_blocks=(2, 2, 2, 2)``, and
    ``stage_strides=(1, 2, 2, 2)``. No attention or feature-fusion algorithm
    is introduced by this refactoring.
    """

    def __init__(
        self,
        in_channels: int = 2,
        stem_channels: int = 32,
        stem_stride: Sequence[int] = (4, 2, 2),
        stage_channels: Sequence[int] = (64, 128, 256),
        stage_blocks: Sequence[int] = (2, 2, 2),
        stage_strides: Sequence[int] = (2, 2, 2),
        head_features: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = _positive_integer(in_channels, "in_channels")
        stem_channels = _positive_integer(stem_channels, "stem_channels")
        head_features = _positive_integer(head_features, "head_features")
        if len(stem_stride) != 3:
            raise ValueError("stem_stride must contain exactly three integers")
        stem_stride = tuple(
            _positive_integer(value, "stem_stride") for value in stem_stride
        )
        if not stage_channels or not (
            len(stage_channels) == len(stage_blocks) == len(stage_strides)
        ):
            raise ValueError(
                "stage_channels, stage_blocks and stage_strides must have "
                "the same nonzero length"
            )
        stage_channels = tuple(
            _positive_integer(value, "stage_channels") for value in stage_channels
        )
        stage_blocks = tuple(
            _positive_integer(value, "stage_blocks") for value in stage_blocks
        )
        stage_strides = tuple(
            _positive_integer(value, "stage_strides") for value in stage_strides
        )
        if not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be a number in [0, 1)")

        self.stem = nn.Sequential(
            nn.Conv3d(
                self.in_channels, stem_channels, kernel_size=3,
                stride=stem_stride, padding=1, bias=False,
            ),
            nn.BatchNorm3d(stem_channels),
            nn.ReLU(inplace=True),
        )
        stages = []
        previous_channels = stem_channels
        for channels, blocks, stride in zip(
            stage_channels, stage_blocks, stage_strides, strict=True
        ):
            layers = [ResidualBlock3D(previous_channels, channels, stride)]
            layers.extend(ResidualBlock3D(channels, channels) for _ in range(blocks - 1))
            stages.append(nn.Sequential(*layers))
            previous_channels = channels
        self.stages = nn.ModuleList(stages)
        self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Sequential(
            nn.Linear(previous_channels, head_features),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(head_features, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``[batch, 1]`` from ``[batch, channels, depth, height, width]``."""
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected [B, {self.in_channels}, D, H, W], got {tuple(x.shape)}"
            )
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.avg_pool(x).flatten(1)
        return self.fc(x)


def build_model(config: Mapping[str, Any]) -> StackedResNet3D:
    """Build from a complete YAML dictionary or its ``model`` subsection."""
    model_config = config.get("model", config)
    if not isinstance(model_config, Mapping):
        raise ValueError("model configuration must be a dictionary")
    return StackedResNet3D(**dict(model_config))
