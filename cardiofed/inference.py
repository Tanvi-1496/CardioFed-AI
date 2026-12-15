"""Load trained models and explain single ECGs."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from cardiofed import paths
from cardiofed.constants import CLASSES, HOSPITALS
from cardiofed.data.cohort import load_split
from cardiofed.evaluation.calibration import calibrated_probabilities
from cardiofed.explain.gradcam import grad_cam
from cardiofed.explain.regions import top_regions
from cardiofed.explain.shap_values import shap_attribution
from cardiofed.models import build_model
from cardiofed.training import pick_device, predict_logits

BACKGROUND_SIZE = 32


@dataclass
class TrainedModel:
    model: nn.Module
    temperature: float
    cohort: str


@lru_cache(maxsize=4)
def load_trained(run_id: str) -> TrainedModel:
    path = paths.run_dir(run_id) / "model.pt"
    if not path.exists():
        raise LookupError(f"run {run_id!r} has no saved model")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["state"])
    return TrainedModel(
        model.to(pick_device()).eval(), checkpoint["temperature"], checkpoint["config"]["cohort"]
    )


def load_record(cohort: str, record_id: str) -> tuple[np.ndarray, int]:
    """One held-out test ECG by an id such as ``beta-17``, already preprocessed."""
    hospital, _, index = record_id.partition("-")
    if hospital not in HOSPITALS or not index.isdecimal():
        raise LookupError(f"unknown record {record_id!r}")
    split = load_split(cohort, hospital, "test")
    if int(index) >= len(split):
        raise LookupError(f"unknown record {record_id!r}")
    return np.array(split.signals[int(index)]), int(split.labels[int(index)])


def predict(trained: TrainedModel, signal: np.ndarray) -> dict:
    logits = predict_logits(trained.model, signal[None])
    probabilities = calibrated_probabilities(logits, trained.temperature)[0]
    return {
        "predicted": CLASSES[int(probabilities.argmax())],
        "confidence": float(probabilities.max()),
        "probabilities": dict(zip(CLASSES, probabilities.tolist(), strict=True)),
        "temperature": trained.temperature,
    }


def _background(cohort: str, hospital: str) -> np.ndarray:
    """Evenly spaced training ECGs from one hospital, as SHAP's reference point."""
    signals = load_split(cohort, hospital, "train").signals
    rows = np.linspace(0, len(signals) - 1, min(BACKGROUND_SIZE, len(signals))).astype(int)
    return np.array(signals[rows])


def explain(trained: TrainedModel, signal: np.ndarray, target: str, method: str, hospital: str):
    """Explain the score of class ``target`` with ``gradcam`` or ``shap``."""
    index = CLASSES.index(target)
    if method == "gradcam":
        heat = grad_cam(trained.model, signal, index)
        return {"relevance": heat, "values": None, "regions": top_regions(heat), "leads": None}
    result = shap_attribution(trained.model, signal, index, _background(trained.cohort, hospital))
    values = result.pop("values")
    # Single samples are noisy, so regions use a 100 ms moving average of the magnitude.
    smooth = np.convolve(np.abs(values).sum(0), np.ones(10) / 10, mode="same")
    return {
        "relevance": smooth / max(smooth.max(), 1e-12),
        "values": values,
        "regions": top_regions(smooth),
        "leads": np.abs(values).sum(1) / max(np.abs(values).sum(), 1e-12),
        **result,
    }
