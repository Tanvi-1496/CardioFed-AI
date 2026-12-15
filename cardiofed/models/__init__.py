"""Both models offer ``features(x)`` and ``classify(features)`` so Grad-CAM can treat them alike."""

from torch import nn

from cardiofed.models.cnn import ECGConvNet
from cardiofed.models.transformer import ECGTransformer

MODELS: dict[str, type[nn.Module]] = {"cnn": ECGConvNet, "transformer": ECGTransformer}


def build_model(name: str) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
