"""SHAP attributions for every lead and sample, using expected gradients."""

import warnings

import numpy as np
import shap
import torch
from torch import nn


def shap_attribution(
    model: nn.Module,
    signal: np.ndarray,
    target: int,
    background: np.ndarray,
    samples: int = 200,
    seed: int = 0,
) -> dict:
    """Explain the logit of class ``target`` for one ``(12, 1000)`` ECG.

    Positive values push towards the class and negative values push away from it, relative to
    the average background ECG. The values should add up to ``logit - baseline``. The estimate
    is sampled, so the remaining gap is returned as ``residual``.
    """
    device = next(model.parameters()).device
    model.eval()
    reference = torch.from_numpy(np.ascontiguousarray(background)).to(device)
    x = torch.from_numpy(signal[None]).to(device)
    explainer = shap.GradientExplainer(_OneLogit(model, target), reference)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = np.asarray(explainer.shap_values(x, nsamples=samples, rseed=seed))
    values = values.reshape(signal.shape)
    with torch.inference_mode():
        logit = model(x)[0, target].item()
        baseline = model(reference)[:, target].mean().item()
    return {
        "values": values.astype(np.float32),
        "logit": logit,
        "baseline": baseline,
        "residual": float(logit - baseline - values.sum()),
    }


class _OneLogit(nn.Module):
    """Limits the explainer to one class, so the other four are not computed."""

    def __init__(self, model: nn.Module, target: int):
        super().__init__()
        self.model, self.target = model, target

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[:, self.target : self.target + 1]
