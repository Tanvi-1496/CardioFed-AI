"""Read PTB-XL rhythm labels and 100 Hz waveforms."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from cardiofed.constants import (
    CLASSES,
    LEADS,
    NUM_LEADS,
    RHYTHM_TO_CLASS,
    SIGNAL_LENGTH,
    UNMAPPED_RHYTHMS,
)
from cardiofed.data.cohort import Records


def rhythm_class(scp_codes: dict[str, float]) -> str | None:
    """Map a record's SCP statements to one class, or ``None`` if it has no single answer.

    Rhythm statements in PTB-XL carry a likelihood of 0, meaning "not stated", so what counts
    is whether the statement is present.
    """
    if any(code in scp_codes for code in UNMAPPED_RHYTHMS):
        return None
    classes = {RHYTHM_TO_CLASS[code] for code in scp_codes if code in RHYTHM_TO_CLASS}
    return classes.pop() if len(classes) == 1 else None


def read_metadata(root: Path) -> pd.DataFrame:
    """All PTB-XL records that map to exactly one rhythm class."""
    path = root / "ptbxl_database.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run: python scripts/download_ptbxl.py --out {root}"
        )
    table = pd.read_csv(path, index_col="ecg_id")
    table["rhythm"] = table["scp_codes"].map(ast.literal_eval).map(rhythm_class)
    table = table[table["rhythm"].notna()].copy()
    table["label"] = table["rhythm"].map(CLASSES.index)
    return table


def _read_waveform(path: Path) -> np.ndarray:
    signal, fields = wfdb.rdsamp(str(path))
    names = [name.upper() for name in fields["sig_name"]]
    order = [names.index(lead.upper()) for lead in LEADS]
    signal = signal[:, order].T
    if signal.shape != (NUM_LEADS, SIGNAL_LENGTH):
        raise ValueError(f"unexpected signal shape {signal.shape} in {path}")
    return signal.astype(np.float32)


def load_ptbxl(root: Path) -> Records:
    table = read_metadata(root)
    with ThreadPoolExecutor(16) as pool:
        signals = list(pool.map(lambda name: _read_waveform(root / name), table["filename_lr"]))
    return Records(
        signals=np.stack(signals),
        labels=table["label"].to_numpy(int),
        patients=table["patient_id"].to_numpy(int),
        folds=table["strat_fold"].to_numpy(int),
        sites=table["site"].fillna(-1).to_numpy(int),
        source="ptbxl",
    )
