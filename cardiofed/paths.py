"""Where data and generated artefacts live. Override the roots with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("CARDIOFED_DATA_DIR", ROOT / "data"))


def artifacts_dir() -> Path:
    return Path(os.environ.get("CARDIOFED_ARTIFACTS_DIR", ROOT / "artifacts"))


def raw_ptbxl_dir() -> Path:
    return data_dir() / "raw" / "ptb-xl"


def cohort_dir(cohort: str) -> Path:
    """A cohort is one prepared hospital partition, such as ``ptbxl-site`` or ``synthetic-iid``."""
    if not cohort.replace("-", "").replace("_", "").replace(".", "").isalnum() or ".." in cohort:
        raise ValueError(f"invalid cohort name: {cohort!r}")
    return data_dir() / "processed" / cohort


def run_dir(run_id: str) -> Path:
    if not run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"invalid run id: {run_id!r}")
    return artifacts_dir() / "runs" / run_id


def database_path() -> Path:
    return artifacts_dir() / "cardiofed.db"
