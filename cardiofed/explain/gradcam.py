"""Grad-CAM along the time axis of an ECG."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cardiofed.constants import SIGNAL_LENGTH


def grad_cam(model: nn.Module, signal: np.ndarray, target: int) -> np.ndarray:
    """Relevance of every sample for class ``target``, scaled to 0..1.

    The map has one value per feature step (80 ms for the CNN, 100 ms for the Transformer) and
    is interpolated to the 1000 input samples. All leads share it, because the first
    convolution already mixes them.
    """
    device = next(model.parameters()).device
    model.eval()
    with torch.enable_grad():
        features = model.features(torch.from_numpy(signal[None]).to(device)).detach()
        features.requires_grad_(True)
        score = model.classify(features)[0, target]
        (gradient,) = torch.autograd.grad(score, features)
    weights = gradient.mean(dim=-1, keepdim=True)
    heat = F.relu((weights * features.detach()).sum(dim=1, keepdim=True))
    heat = F.interpolate(heat, size=SIGNAL_LENGTH, mode="linear", align_corners=False)[0, 0]
    peak = heat.max()
    return (heat / peak if peak > 0 else heat).cpu().numpy()
