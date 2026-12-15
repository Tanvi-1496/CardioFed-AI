import io
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from cardiofed import inference
from cardiofed.config import RunConfig
from cardiofed.constants import CLASSES, LEADS
from cardiofed.data.synthetic import synthetic_ecg
from cardiofed.runner import execute


@pytest.fixture
def api(cohort):
    inference.load_trained.cache_clear()
    with TestClient(app) as client:
        yield client


@pytest.fixture
def run_id(cohort):
    return execute(RunConfig(cohort=cohort, rounds=1))


def test_health_cohort_and_records(api, cohort):
    health = api.get("/api/health").json()
    assert health["status"] == "ok" and health["cohorts"] == [cohort]
    assert len(api.get(f"/api/cohorts/{cohort}").json()["hospitals"]) == 4
    url = f"/api/cohorts/{cohort}/records"
    everything = api.get(url, params={"hospital": "beta"}).json()
    assert everything and all(set(r) == {"id", "label"} for r in everything)
    rhythm = everything[0]["label"]
    filtered = api.get(url, params={"hospital": "beta", "rhythm": rhythm}).json()
    assert filtered == [r for r in everything if r["label"] == rhythm]
    assert api.get(url, params={"hospital": "omega"}).status_code == 422
    assert api.get("/api/cohorts/missing").status_code == 404
    assert api.get("/api/cohorts/..%5Cescape").status_code in (404, 422)


def test_runs_and_comparison(api, run_id):
    (listed,) = api.get("/api/runs").json()
    assert listed["id"] == run_id and 0 <= listed["test"]["macro_f1"] <= 1
    detail = api.get(f"/api/runs/{run_id}").json()
    assert len(detail["rounds"]) == 1 and len(detail["evaluation"]["hospitals"]) == 4
    (group,) = api.get("/api/comparison").json()
    assert group["run_ids"] == [run_id] and group["metrics"]["macro_f1"]["std"] is None
    assert api.get("/api/runs/unknown").status_code == 404


def test_predict_and_explain_a_held_out_record(api, run_id):
    body = {"run_id": run_id, "record_id": "alpha-0"}
    prediction = api.post("/api/predict", json=body).json()
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    assert prediction["label"] in CLASSES and np.shape(prediction["signal"]) == (12, 1000)
    for method in ("gradcam", "shap"):
        request = {**body, "method": method, "target": prediction["predicted"]}
        result = api.post("/api/explain", json=request).json()
        assert len(result["relevance"]) == 1000
        assert (np.shape(result["values"]) == (12, 1000)) == (method == "shap")


def test_upload_matches_direct_preprocessing(api, run_id):
    signal = synthetic_ecg("AF", np.random.default_rng(0))
    table = pd.DataFrame(signal.T, columns=LEADS)[list(reversed(LEADS))]  # order must not matter
    files = {"file": ("ecg.csv", io.BytesIO(table.to_csv(index=False).encode()))}
    parsed = api.post("/api/ecg/parse", files=files, data={"sampling_rate": 100}).json()["signal"]
    assert np.allclose(parsed, signal, atol=1e-4)
    prediction = api.post("/api/predict", json={"run_id": run_id, "signal": parsed}).json()
    assert prediction["label"] is None and prediction["predicted"] in CLASSES


@pytest.mark.parametrize("content", [b"", b"hello,world\n1,2", b"1,2,3\n4,5,6", b"\x00\xff\x00"])
def test_bad_uploads_are_rejected(api, content):
    response = api.post("/api/ecg/parse", files={"file": ("ecg.csv", content)})
    assert response.status_code == 422, response.text


def test_bad_requests_are_rejected(api, run_id):
    assert api.post("/api/predict", json={"run_id": run_id}).status_code == 422
    for record in ("alpha-99999", "omega-1", "alpha-x", "../alpha-1"):
        body = {"run_id": run_id, "record_id": record}
        assert api.post("/api/predict", json=body).status_code == 404
    short = {"run_id": run_id, "signal": [[0.0] * 10] * 12}
    assert api.post("/api/predict", json=short).status_code == 422
    assert api.post("/api/predict", json={"run_id": "x/../y", "record_id": "alpha-0"}).is_error


def test_training_can_be_started_followed_and_blocked(api, cohort, monkeypatch):
    body = {"cohort": cohort, "rounds": 1}
    monkeypatch.setenv("CARDIOFED_ALLOW_TRAINING", "false")
    assert api.post("/api/runs", json=body).status_code == 403
    monkeypatch.setenv("CARDIOFED_ALLOW_TRAINING", "true")
    assert api.post("/api/runs", json={**body, "cohort": "missing"}).status_code == 404
    started = api.post("/api/runs", json=body)
    assert started.status_code == 202
    assert api.post("/api/runs", json=body).status_code == 409
    for _ in range(240):
        run = api.get(f"/api/runs/{started.json()['run_id']}")
        if run.status_code == 200 and run.json()["status"] != "running":
            break
        time.sleep(0.5)
    assert run.json()["status"] == "completed", run.text
