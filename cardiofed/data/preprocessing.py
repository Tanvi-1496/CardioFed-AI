"""Signal conditioning applied to every ECG, at training time and at inference time."""

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from cardiofed.constants import NUM_LEADS, SAMPLING_RATE, SIGNAL_LENGTH

LOW_CUT = 0.5  # Hz: removes baseline wander
HIGH_CUT = 40.0  # Hz: removes mains interference and most muscle noise
CLIP = 10.0  # standard deviations

_BANDPASS = butter(3, (LOW_CUT, HIGH_CUT), btype="bandpass", fs=SAMPLING_RATE, output="sos")


def preprocess(signals: np.ndarray) -> np.ndarray:
    """Filter and normalise ECGs shaped ``(..., leads, samples)`` at 100 Hz.

    Each lead of each record is scaled by its own mean and standard deviation, so no
    statistic is ever shared between records, splits or hospitals.
    """
    signals = np.asarray(signals, dtype=np.float64)
    if signals.shape[-2:] != (NUM_LEADS, SIGNAL_LENGTH):
        raise ValueError(
            f"expected (..., {NUM_LEADS}, {SIGNAL_LENGTH}) at {SAMPLING_RATE} Hz, "
            f"got {signals.shape}"
        )
    if not np.isfinite(signals).all():
        raise ValueError("the signal contains missing or infinite values")
    filtered = sosfiltfilt(_BANDPASS, signals, axis=-1)
    centred = filtered - filtered.mean(axis=-1, keepdims=True)
    scale = centred.std(axis=-1, keepdims=True)
    # A flat (disconnected) lead stays at zero instead of being blown up.
    normalised = np.where(scale > 1e-6, centred / np.maximum(scale, 1e-6), 0.0)
    return np.clip(normalised, -CLIP, CLIP).astype(np.float32)


def standardise_upload(signal: np.ndarray, sampling_rate: int) -> np.ndarray:
    """Bring an uploaded ECG to ``(12, 1000)`` at 100 Hz: orient, resample, then crop.

    Recordings shorter than ten seconds are rejected rather than padded, because padding
    would create a segment the models have never seen.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 2 or NUM_LEADS not in signal.shape:
        raise ValueError(f"expected a two-dimensional 12-lead signal, got shape {signal.shape}")
    if signal.shape[0] != NUM_LEADS:
        signal = signal.T
    if not np.isfinite(signal).all():
        raise ValueError("the signal contains missing or infinite values")
    if not 50 <= sampling_rate <= 2000:
        raise ValueError("the sampling rate must be between 50 and 2000 Hz")
    if sampling_rate != SAMPLING_RATE:
        divisor = np.gcd(SAMPLING_RATE, sampling_rate)
        signal = resample_poly(
            signal, SAMPLING_RATE // divisor, sampling_rate // divisor, axis=-1, padtype="line"
        )
    if signal.shape[1] < SIGNAL_LENGTH:
        raise ValueError("the recording must last at least 10 seconds")
    return signal[:, :SIGNAL_LENGTH]
