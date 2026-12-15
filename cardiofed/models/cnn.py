"""A residual 1D CNN for 12-lead ECGs."""

import torch
from torch import nn

from cardiofed.constants import NUM_CLASSES, NUM_LEADS


def _norm(channels: int) -> nn.GroupNorm:
    # GroupNorm keeps no running statistics. BatchNorm's would differ between hospitals and
    # would be averaged into values that fit none of them.
    return nn.GroupNorm(8, channels)


class ResidualBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(inputs, outputs, 9, stride=stride, padding=4, bias=False),
            _norm(outputs),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(outputs, outputs, 9, padding=4, bias=False),
            _norm(outputs),
        )
        self.skip = (
            nn.Identity()
            if inputs == outputs and stride == 1
            else nn.Conv1d(inputs, outputs, 1, stride=stride, bias=False)
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(x) + self.skip(x))


class ECGConvNet(nn.Module):
    """``(batch, 12, 1000)`` -> 125 feature steps of 80 ms -> class logits."""

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(NUM_LEADS, 32, 15, stride=2, padding=7, bias=False), _norm(32), nn.GELU()
        )
        self.blocks = nn.Sequential(
            ResidualBlock(32, 32, 1, dropout),
            ResidualBlock(32, 64, 2, dropout),
            ResidualBlock(64, 128, 2, dropout),
            ResidualBlock(128, 128, 1, dropout),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, NUM_CLASSES))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Feature maps shaped ``(batch, channels, time)``, used by Grad-CAM."""
        return self.blocks(self.stem(x))

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features.mean(dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.features(x))
