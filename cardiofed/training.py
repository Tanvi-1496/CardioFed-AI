"""The local training loop. Hospitals and the centralised baseline both use this code."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cardiofed.config import RunConfig
from cardiofed.constants import NUM_CLASSES
from cardiofed.data.cohort import HospitalSplit


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Batchable:
    """Records held on the training device."""

    signals: torch.Tensor
    labels: torch.Tensor

    @classmethod
    def from_splits(cls, splits: list[HospitalSplit], device: torch.device) -> Batchable:
        signals = np.concatenate([np.asarray(s.signals) for s in splits])
        labels = np.concatenate([s.labels for s in splits])
        return cls(torch.from_numpy(signals).to(device), torch.from_numpy(labels).to(device))

    def __len__(self) -> int:
        return len(self.labels)


def class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Square-root inverse-frequency weights from the data this trainer can see.

    The square root softens the correction, because full inverse frequency lets a handful of
    rare records dominate a small hospital. Classes the hospital lacks get a weight of zero.
    """
    counts = torch.bincount(labels, minlength=NUM_CLASSES).float()
    weights = torch.where(counts > 0, counts.clamp(min=1).rsqrt(), 0.0)
    return weights / (weights * counts).sum() * counts.sum()


def learning_rate(config: RunConfig, round_number: int) -> float:
    """Cosine decay over the rounds, from the base rate to 5% of it."""
    progress = (round_number - 1) / max(config.rounds - 1, 1)
    return config.learning_rate * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model: nn.Module, config: RunConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )


def train_round(
    model: nn.Module,
    data: Batchable,
    config: RunConfig,
    round_number: int,
    generator: torch.Generator,
    proximal_mu: float = 0.0,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Train for ``local_epochs`` and return the mean classification loss.

    With ``proximal_mu > 0`` this minimises the FedProx objective,
    ``loss + mu / 2 * ||w - w_global||^2``, where ``w_global`` is the model as received.
    """
    optimizer = optimizer or make_optimizer(model, config)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(config, round_number)
    weights = class_weights(data.labels)
    received = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else []
    total, seen = 0.0, 0
    model.train()
    for _ in range(config.local_epochs):
        order = torch.randperm(len(data), generator=generator)
        for rows in order.split(config.batch_size):
            rows = rows.to(data.labels.device)
            loss = F.cross_entropy(model(data.signals[rows]), data.labels[rows], weight=weights)
            objective = loss
            if received:
                drift = sum(
                    (p - start).square().sum()
                    for p, start in zip(model.parameters(), received, strict=True)
                )
                objective = loss + proximal_mu / 2 * drift
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(rows)
            seen += len(rows)
    return total / seen


@torch.inference_mode()
def predict_logits(model: nn.Module, signals, batch_size: int = 512) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    output = []
    for start in range(0, len(signals), batch_size):
        batch = signals[start : start + batch_size]
        if isinstance(batch, np.ndarray):
            batch = torch.from_numpy(np.array(batch))
        output.append(model(batch.to(device)).float().cpu().numpy())
    return np.concatenate(output)
