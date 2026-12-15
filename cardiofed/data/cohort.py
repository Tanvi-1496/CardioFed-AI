"""The on-disk layout that keeps every hospital's ECGs in a folder of its own.

    data/processed/<cohort>/manifest.json
    data/processed/<cohort>/<hospital>/{train,val,test}_{signals,labels,patients}.npy
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass

import numpy as np

from cardiofed import paths
from cardiofed.constants import CLASSES, HOSPITAL_NAMES, HOSPITALS, NUM_CLASSES, SPLITS

VAL_FOLD, TEST_FOLD = 9, 10  # PTB-XL's recommended split; its folds never divide a patient


@dataclass
class Records:
    """Raw ECGs and their labels before they are divided between hospitals."""

    signals: np.ndarray  # (records, 12, 1000), millivolts
    labels: np.ndarray
    patients: np.ndarray
    folds: np.ndarray  # 1..10
    sites: np.ndarray  # recording site, -1 when unknown
    source: str


@dataclass
class HospitalSplit:
    """One hospital's preprocessed records for one split."""

    signals: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


def _pseudonyms(patients: np.ndarray, salt: bytes) -> np.ndarray:
    def digest(patient: int) -> str:
        return hashlib.blake2b(str(int(patient)).encode(), key=salt, digest_size=8).hexdigest()

    lookup = {patient: digest(patient) for patient in np.unique(patients)}
    return np.array([lookup[patient] for patient in patients])


def build_cohort(
    records: Records, name: str, strategy: str = "site", alpha: float = 0.5, seed: int = 42
) -> dict:
    """Preprocess records, divide them between hospitals and write the cohort to disk."""
    from cardiofed.data.partition import assign_hospitals
    from cardiofed.data.preprocessing import preprocess

    hospital = assign_hospitals(records, strategy, alpha, seed)
    split = np.where(
        records.folds == TEST_FOLD, "test", np.where(records.folds == VAL_FOLD, "val", "train")
    )
    for part in SPLITS:
        elsewhere = records.patients[split != part]
        if np.isin(records.patients[split == part], elsewhere).any():
            raise ValueError(f"a patient appears in {part} and in another split")

    # The salt is thrown away, so pseudonyms cannot be traced back to dataset identifiers.
    pseudonyms = _pseudonyms(records.patients, secrets.token_bytes(32))
    root = paths.cohort_dir(name)
    manifest = {
        "name": name,
        "source": records.source,
        "strategy": strategy,
        "alpha": alpha if strategy == "dirichlet" else None,
        "seed": seed,
        "classes": list(CLASSES),
        "hospitals": {},
    }
    for index, key in enumerate(HOSPITALS):
        folder = root / key
        folder.mkdir(parents=True, exist_ok=True)
        entry = {"name": HOSPITAL_NAMES[key], "splits": {}}
        for part in SPLITS:
            rows = np.flatnonzero((hospital == index) & (split == part))
            if len(rows) == 0:
                raise ValueError(f"{HOSPITAL_NAMES[key]} has no {part} records; change the seed")
            np.save(folder / f"{part}_signals.npy", preprocess(records.signals[rows]))
            np.save(folder / f"{part}_labels.npy", records.labels[rows].astype(np.int64))
            np.save(folder / f"{part}_patients.npy", pseudonyms[rows])
            counts = np.bincount(records.labels[rows], minlength=NUM_CLASSES)
            entry["splits"][part] = {
                "records": len(rows),
                "patients": len(np.unique(pseudonyms[rows])),
                "class_counts": dict(zip(CLASSES, counts.tolist(), strict=True)),
            }
        manifest["hospitals"][key] = entry
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_manifest(cohort: str) -> dict:
    path = paths.cohort_dir(cohort) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"cohort {cohort!r} has not been prepared ({path} is missing)")
    return json.loads(path.read_text(encoding="utf-8"))


def list_cohorts() -> list[str]:
    root = paths.data_dir() / "processed"
    return sorted(p.parent.name for p in root.glob("*/manifest.json"))


def load_split(cohort: str, hospital: str, split: str) -> HospitalSplit:
    """Open one hospital's records. This is the only way training code reaches ECGs."""
    if hospital not in HOSPITALS or split not in SPLITS:
        raise ValueError(f"unknown hospital or split: {hospital!r}, {split!r}")
    folder = paths.cohort_dir(cohort) / hospital
    return HospitalSplit(
        signals=np.load(folder / f"{split}_signals.npy", mmap_mode="r"),
        labels=np.load(folder / f"{split}_labels.npy"),
    )
