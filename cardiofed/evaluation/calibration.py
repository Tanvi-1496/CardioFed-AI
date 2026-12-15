"""Temperature scaling that can be fitted without pooling validation data.

Each hospital reports its summed negative log-likelihood at a fixed grid of temperatures. The
server adds the lists and picks the minimum, which is exactly what a grid search on pooled
data would choose.
"""

import numpy as np
from scipy.special import log_softmax, softmax

TEMPERATURES = np.geomspace(0.25, 8.0, 101)


def temperature_losses(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Summed negative log-likelihood at every candidate temperature."""
    rows = np.arange(len(labels))
    return np.array([-log_softmax(logits / t, axis=1)[rows, labels].sum() for t in TEMPERATURES])


def best_temperature(hospital_losses: list[np.ndarray]) -> float:
    return float(TEMPERATURES[np.sum(hospital_losses, axis=0).argmin()])


def calibrated_probabilities(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / temperature, axis=1)
