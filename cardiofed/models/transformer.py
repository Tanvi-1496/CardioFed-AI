"""A compact Transformer encoder for 12-lead ECGs."""

import math

import torch
from torch import nn

from cardiofed.constants import NUM_CLASSES, NUM_LEADS, SIGNAL_LENGTH


def sinusoidal_positions(length: int, width: int) -> torch.Tensor:
    position = torch.arange(length).unsqueeze(1)
    rate = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    table = torch.zeros(length, width)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table


class ECGTransformer(nn.Module):
    """``(batch, 12, 1000)`` -> 100 tokens of 100 ms -> encoder -> class logits."""

    def __init__(
        self, width: int = 96, heads: int = 4, depth: int = 4, patch: int = 10, dropout: float = 0.1
    ):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Conv1d(NUM_LEADS, width, 15, padding=7),
            nn.GELU(),
            nn.Conv1d(width, width, patch, stride=patch),
        )
        self.register_buffer(
            "positions", sinusoidal_positions(SIGNAL_LENGTH // patch, width), persistent=False
        )
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, NUM_CLASSES))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Encoded tokens as ``(batch, channels, time)``, used by Grad-CAM."""
        tokens = self.embedding(x).transpose(1, 2)
        return self.encoder(self.dropout(tokens + self.positions)).transpose(1, 2)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features.mean(dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.features(x))
