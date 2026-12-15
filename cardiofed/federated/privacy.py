"""Optional update clipping and Gaussian noise, applied inside the hospital before sending."""

import math

import torch

State = dict[str, torch.Tensor]


def update_norm(before: State, after: State) -> float:
    return math.sqrt(sum((after[k] - before[k]).double().square().sum().item() for k in before))


def privatise_update(
    before: State,
    after: State,
    clip_norm: float,
    noise_multiplier: float,
    generator: torch.Generator | None = None,
) -> State:
    """Scale the hospital's update to at most ``clip_norm``, then add noise to every weight.

    The noise has standard deviation ``noise_multiplier * clip_norm``.
    """
    scale = min(1.0, clip_norm / max(update_norm(before, after), 1e-12))
    output = {}
    for key, start in before.items():
        update = (after[key] - start) * scale
        if noise_multiplier:
            noise = torch.randn(update.shape, generator=generator, dtype=update.dtype)
            update = update + noise * noise_multiplier * clip_norm
        output[key] = start + update
    return output


def hospital_level_epsilon(
    noise_multiplier: float, rounds: int, delta: float = 1e-5
) -> float | None:
    """Epsilon for hiding a hospital's whole contribution, or ``None`` without noise.

    Replacing a hospital's data moves its clipped update by at most ``2 * clip_norm``. One
    Gaussian release is therefore (2 / noise_multiplier^2)-zCDP, rounds add up, and the total
    converts to (epsilon, delta)-DP (Bun and Steinke, 2016). It covers the weights that a
    hospital sends. It does not cover the evaluation counts and losses, which carry no noise.
    """
    if not noise_multiplier:
        return None
    rho = rounds * 2 / noise_multiplier**2
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))
