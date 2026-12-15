"""Assign patients (never individual records) to the four simulated hospitals."""

import numpy as np

from cardiofed.constants import CLASSES, HOSPITALS
from cardiofed.data.cohort import Records

STRATEGIES = ("site", "dirichlet", "iid")


def _dominant(values: np.ndarray) -> int:
    unique, counts = np.unique(values, return_counts=True)
    return int(unique[counts.argmax()])


def _minority_label(labels: np.ndarray) -> int:
    """A patient's most frequent label, preferring an arrhythmia over normal rhythm."""
    abnormal = labels[labels != CLASSES.index("NSR")]
    return _dominant(abnormal) if len(abnormal) else CLASSES.index("NSR")


def assign_hospitals(
    records: Records, strategy: str = "site", alpha: float = 0.5, seed: int = 42
) -> np.ndarray:
    """Return a hospital index for every record.

    ``site``       follows the recording site stored in the dataset. The three largest sites
                   become Alpha, Beta and Gamma, and all remaining sites form Delta.
    ``dirichlet``  draws each class's split across hospitals from Dirichlet(alpha).
    ``iid``        spreads patients evenly at random.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown partition strategy {strategy!r}; choose from {STRATEGIES}")
    rng = np.random.default_rng(seed)
    patients, inverse = np.unique(records.patients, return_inverse=True)
    rows = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
    count = len(HOSPITALS)

    if strategy == "site":
        home = np.array([_dominant(records.sites[r]) for r in rows])
        sites, sizes = np.unique(home[home >= 0], return_counts=True)
        largest = sites[np.argsort(-sizes, kind="stable")][: count - 1]
        hospital = np.full(len(patients), count - 1)
        for index, site in enumerate(largest):
            hospital[home == site] = index
    elif strategy == "iid":
        hospital = rng.permutation(len(patients)) % count
    else:
        label = np.array([_minority_label(records.labels[r]) for r in rows])
        hospital = np.empty(len(patients), dtype=int)
        for value in np.unique(label):
            members = rng.permutation(np.flatnonzero(label == value))
            cuts = np.cumsum(rng.dirichlet([alpha] * count))[:-1] * len(members)
            for index, part in enumerate(np.split(members, cuts.astype(int))):
                hospital[part] = index
    return hospital[inverse]
