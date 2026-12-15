import numpy as np
import pytest
import torch
from torch import nn

from cardiofed.explain.gradcam import grad_cam
from cardiofed.explain.regions import top_regions
from cardiofed.explain.shap_values import shap_attribution
from cardiofed.models import MODELS, build_model


class BurstDetector(nn.Module):
    """Class 1 responds to amplitude in lead II only, so the right explanation is known."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def features(self, x):
        return torch.relu(x[:, 1:2] * self.scale).unfold(2, 10, 10).mean(-1)

    def classify(self, features):
        score = features.mean(-1)
        return torch.cat([-score, score, score * 0, score * 0, score * 0], dim=1)

    def forward(self, x):
        return self.classify(self.features(x))


@pytest.fixture
def burst():
    signal = np.zeros((12, 1000), dtype=np.float32)
    signal[1, 400:500] = 3.0
    signal[7, 700:800] = 3.0  # irrelevant to the model
    return signal


def test_grad_cam_finds_the_burst(burst):
    heat = grad_cam(BurstDetector(), burst, 1)
    assert heat.shape == (1000,)
    assert heat.max() == pytest.approx(1) and heat.min() >= 0
    assert heat[410:490].min() > 0.9
    assert heat[:380].max() == heat[520:].max() == 0
    assert grad_cam(BurstDetector(), burst, 0).max() == 0  # evidence against class 0


def test_shap_finds_the_lead_and_adds_up(burst):
    background = np.zeros((4, 12, 1000), dtype=np.float32)
    result = shap_attribution(BurstDetector(), burst, 1, background)
    values = result["values"]
    assert values[1, 400:500].sum() == pytest.approx(0.3, rel=0.05)
    assert np.abs(np.delete(values, 1, axis=0)).max() == 0
    assert abs(result["residual"]) < 0.02


@pytest.mark.parametrize("name", MODELS)
def test_explanations_run_on_both_models(name):
    torch.manual_seed(0)
    model = build_model(name)
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(12, 1000)).astype(np.float32)
    background = rng.normal(size=(4, 12, 1000)).astype(np.float32)
    heat = grad_cam(model, signal, 2)
    assert np.isfinite(heat).all() and heat.shape == (1000,)
    result = shap_attribution(model, signal, 2, background, samples=20)
    assert result["values"].shape == (12, 1000) and np.isfinite(result["values"]).all()
    again = shap_attribution(model, signal, 2, background, samples=20)
    assert np.allclose(result["values"], again["values"], atol=1e-4)


def test_top_regions_orders_by_share():
    relevance = np.zeros(1000)
    relevance[100:150] = 1.0
    relevance[600:800] = 0.6
    relevance[900:950] = 0.2
    regions = top_regions(relevance)
    assert [(r["start"], r["end"]) for r in regions] == [(6.0, 8.0), (1.0, 1.5)]
    assert top_regions(np.zeros(1000)) == []
