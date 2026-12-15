"""Turn a relevance curve into a short list of time windows a reader can check."""

import numpy as np

from cardiofed.constants import SAMPLING_RATE


def top_regions(relevance: np.ndarray, threshold: float = 0.5, limit: int = 5) -> list[dict]:
    """Contiguous stretches above ``threshold`` of the peak, strongest first."""
    relevance = np.asarray(relevance, dtype=float)
    if relevance.max() <= 0:
        return []
    active = np.concatenate(([False], relevance >= threshold * relevance.max(), [False]))
    edges = np.flatnonzero(active[1:] != active[:-1])
    regions = [
        {
            "start": start / SAMPLING_RATE,
            "end": end / SAMPLING_RATE,
            "share": float(relevance[start:end].sum() / relevance.sum()),
        }
        for start, end in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)
    ]
    return sorted(regions, key=lambda region: -region["share"])[:limit]
