import pytest

from cardiofed.data.cohort import build_cohort
from cardiofed.data.synthetic import synthetic_records


@pytest.fixture(scope="session")
def records():
    return synthetic_records(num_patients=200, seed=1)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Send every data and artefact path to a temporary folder."""
    monkeypatch.setenv("CARDIOFED_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CARDIOFED_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    return tmp_path


@pytest.fixture
def cohort(workspace, records):
    build_cohort(records, "synthetic-site", "site")
    return "synthetic-site"
