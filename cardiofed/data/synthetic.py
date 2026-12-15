"""Synthetic ECGs for tests and smoke runs.

These are sums of Gaussian bumps with rhythm-dependent timing. They exercise the code; they
are not a physiological model, and results on them say nothing about real ECGs.
"""

import numpy as np

from cardiofed.constants import CLASSES, DURATION_SECONDS, NUM_LEADS, SAMPLING_RATE, SIGNAL_LENGTH
from cardiofed.data.cohort import Records

# (offset from the R peak in seconds, width in seconds, amplitude in mV)
_WAVES = {
    "P": (-0.16, 0.025, 0.15),
    "Q": (-0.03, 0.010, -0.12),
    "R": (0.0, 0.012, 1.0),
    "S": (0.03, 0.010, -0.2),
    "T": (0.24, 0.045, 0.3),
}
_LEAD_GAIN = np.array([0.7, 1.0, 0.4, -0.8, 0.3, 0.7, -0.5, 0.4, 0.8, 1.2, 1.1, 0.9])
_CLASS_SHARE = (0.5, 0.15, 0.13, 0.12, 0.1)


def _beat_times(label: str, rng: np.random.Generator) -> np.ndarray:
    if label == "AF":
        intervals = rng.uniform(0.4, 1.1, 40)
    elif label == "SARRH":
        mean = rng.uniform(0.8, 0.95)
        intervals = mean * (1 + 0.22 * np.sin(np.arange(40) * rng.uniform(1.0, 1.4)))
    else:
        low, high = {"NSR": (65, 90), "TACHY": (110, 150), "BRADY": (40, 54)}[label]
        intervals = 60 / rng.uniform(low, high) * rng.normal(1, 0.015, 40)
    times = rng.uniform(0, 0.5) + np.cumsum(intervals)
    return times[times < DURATION_SECONDS + 0.5]


def synthetic_ecg(label: str, rng: np.random.Generator) -> np.ndarray:
    """One raw 12-lead ECG in millivolts, shaped ``(12, 1000)``."""
    t = np.arange(SIGNAL_LENGTH) / SAMPLING_RATE
    trace = np.zeros(SIGNAL_LENGTH)
    for beat in _beat_times(label, rng):
        for name, (offset, width, amplitude) in _WAVES.items():
            if name == "P" and label == "AF":
                continue
            trace += amplitude * np.exp(-((t - beat - offset) ** 2) / (2 * width**2))
    if label == "AF":  # fibrillatory baseline instead of P waves
        trace += 0.06 * np.sin(2 * np.pi * rng.uniform(5, 8) * t)
    gains = _LEAD_GAIN * rng.normal(1, 0.1, NUM_LEADS)
    wander = 0.1 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6.28))
    return gains[:, None] * trace + wander + rng.normal(0, 0.03, (NUM_LEADS, SIGNAL_LENGTH))


def synthetic_records(num_patients: int = 400, seed: int = 0) -> Records:
    """A small cohort with one to three records per patient and a site-dependent class mix."""
    rng = np.random.default_rng(seed)
    signals, labels, patients, folds, sites = [], [], [], [], []
    for patient in range(num_patients):
        site = int(rng.choice(4, p=(0.4, 0.25, 0.2, 0.15)))
        share = np.array(_CLASS_SHARE)
        share[1 + site] *= 2.5
        fold = patient % 10 + 1
        for _ in range(rng.integers(1, 4)):
            label = int(rng.choice(len(CLASSES), p=share / share.sum()))
            signals.append(synthetic_ecg(CLASSES[label], rng))
            labels.append(label)
            patients.append(patient)
            folds.append(fold)
            sites.append(site)
    return Records(
        signals=np.stack(signals).astype(np.float32),
        labels=np.array(labels),
        patients=np.array(patients),
        folds=np.array(folds),
        sites=np.array(sites),
        source="synthetic",
    )
