import pytest
import torch

from cardiofed.config import RunConfig
from cardiofed.models import MODELS, build_model
from cardiofed.training import Batchable, class_weights, learning_rate, train_round


@pytest.mark.parametrize(("name", "steps"), [("cnn", 125), ("transformer", 100)])
def test_shapes_and_feature_path(name, steps):
    model = build_model(name).eval()
    x = torch.randn(3, 12, 1000)
    features = model.features(x)
    assert features.shape[0] == 3 and features.shape[2] == steps
    assert torch.allclose(model.classify(features), model(x))
    assert model(x).shape == (3, 5)


@pytest.mark.parametrize("name", MODELS)
def test_models_hold_no_state_that_averaging_would_corrupt(name):
    model = build_model(name)
    assert set(model.state_dict()) == {key for key, _ in model.named_parameters()}


def test_class_weights_are_balanced_and_ignore_missing_classes():
    labels = torch.tensor([0] * 100 + [1] * 25 + [2])
    weights = class_weights(labels)
    assert weights[1] / weights[0] == pytest.approx(2)
    assert weights[3] == weights[4] == 0
    assert weights[labels].mean() == pytest.approx(1)


def test_learning_rate_decays_from_base_to_five_percent():
    config = RunConfig(rounds=10)
    rates = [learning_rate(config, r) for r in range(1, 11)]
    assert rates[0] == pytest.approx(1e-3) and rates[-1] == pytest.approx(5e-5)
    assert rates == sorted(rates, reverse=True)
    assert learning_rate(RunConfig(rounds=1), 1) == pytest.approx(1e-3)


def _train(mu: float, epochs: int = 8):
    torch.manual_seed(0)
    model = build_model("cnn")
    start = [p.detach().clone() for p in model.parameters()]
    data = Batchable(torch.randn(32, 12, 1000), torch.arange(32) % 5)
    config = RunConfig(local_epochs=epochs, batch_size=16)
    loss = train_round(model, data, config, 1, torch.Generator().manual_seed(0), mu)
    drift = sum((p - s).square().sum() for p, s in zip(model.parameters(), start, strict=True))
    return loss, drift.sqrt().item()


def test_training_learns_and_proximal_term_limits_drift():
    first, _ = _train(0.0, epochs=1)
    later, free = _train(0.0)
    _, held = _train(10.0)
    assert later < first
    assert held < 0.7 * free


def test_config_rejects_bad_values():
    with pytest.raises(ValueError, match="rounds"):
        RunConfig(rounds=0)
    with pytest.raises(ValueError, match="hospital"):
        RunConfig(mode="local")
    with pytest.raises(ValueError, match="clip_norm"):
        RunConfig(noise_multiplier=1.0)
    with pytest.raises(ValueError, match="unknown"):
        RunConfig.from_dict({"epochs": 3})
