"""HTTP API. Start it with ``uvicorn backend.main:app``; interactive docs are at ``/docs``."""

import io
import os
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.jobs import TrainingJobs
from backend.schemas import EcgRequest, ExplainRequest, Hospital, RunRequest
from cardiofed import __version__, inference, tracking
from cardiofed.config import RunConfig
from cardiofed.constants import CLASS_NAMES, CLASSES, HOSPITALS, LEADS, SAMPLING_RATE
from cardiofed.data.cohort import list_cohorts, load_split, read_manifest
from cardiofed.data.preprocessing import preprocess, standardise_upload
from cardiofed.reporting import group_runs
from cardiofed.training import pick_device

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
jobs = TrainingJobs()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    jobs.stop()


app = FastAPI(
    title="CardioFed AI",
    version=__version__,
    description="Federated ECG arrhythmia classification. A research prototype, not a medical "
    "device. The API has no authentication, so keep it on a trusted machine.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CARDIOFED_CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(LookupError)
@app.exception_handler(FileNotFoundError)
async def not_found(_: Request, error: Exception):
    detail = error.args[0] if error.args else "not found"
    return JSONResponse({"detail": str(detail)}, status_code=404)


@app.exception_handler(ValueError)
async def bad_value(_: Request, error: ValueError):
    return JSONResponse({"detail": str(error)}, status_code=422)


def _rounded(values: np.ndarray, digits: int = 3) -> list:
    return np.round(np.asarray(values, dtype=float), digits).tolist()


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "device": str(pick_device()),
        "cohorts": list_cohorts(),
        "training": jobs.busy,
        "training_allowed": _training_allowed(),
        "classes": CLASS_NAMES,
        "leads": LEADS,
        "sampling_rate": SAMPLING_RATE,
    }


@app.get("/api/cohorts/{cohort}")
def cohort(cohort: str) -> dict:
    """How a dataset is divided between the hospitals: sizes and class counts, no ECGs."""
    return read_manifest(cohort)


@app.get("/api/runs")
def runs() -> list[dict]:
    """Every recorded experiment with its headline results, newest first."""
    output = []
    for run in tracking.list_runs():
        evaluation = run.pop("evaluation")
        test = evaluation["test"] if evaluation else {}
        names = ("accuracy", "macro_f1", "roc_auc", "brier", "ece")
        run["test"] = {name: test[name] for name in names} if evaluation else None
        run["source"] = evaluation["source"] if evaluation else None
        output.append(run)
    return output


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str) -> dict:
    """One experiment with every round and its full test evaluation."""
    run = tracking.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"unknown run {run_id!r}")
    return run


def _training_allowed() -> bool:
    return os.environ.get("CARDIOFED_ALLOW_TRAINING", "true").lower() == "true"


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest) -> dict:
    """Start a training run in the background. Poll ``GET /api/runs/{run_id}`` to follow it."""
    if not _training_allowed():
        raise HTTPException(403, "starting runs is switched off on this server")
    read_manifest(request.cohort)  # 404 before starting a process that would only fail
    config = RunConfig.from_dict(request.model_dump())
    try:
        return {"run_id": jobs.start(config)}
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error


@app.get("/api/comparison")
def comparison() -> list[dict]:
    """Completed experiments grouped over seeds, as mean and standard deviation."""
    return group_runs(tracking.list_runs())


@app.get("/api/cohorts/{cohort}/records")
def records(
    cohort: str,
    hospital: Hospital,
    rhythm: str | None = Query(None, description="Keep one class only, such as AF"),
    limit: int = Query(50, ge=1, le=200),
) -> list[dict]:
    """List held-out test records. Only an index and the label are exposed."""
    labels = load_split(cohort, hospital, "test").labels
    rows = range(len(labels))
    if rhythm is not None:
        if rhythm not in CLASSES:
            raise HTTPException(422, f"unknown rhythm {rhythm!r}")
        rows = np.flatnonzero(labels == CLASSES.index(rhythm)).tolist()
    return [{"id": f"{hospital}-{i}", "label": CLASSES[labels[i]]} for i in list(rows)[:limit]]


@app.post("/api/ecg/parse")
def parse_upload(
    file: UploadFile = File(description="CSV with one column per lead"),
    sampling_rate: int = Form(500, ge=50, le=2000),
) -> dict:
    """Read a 12-lead CSV and return ten seconds at 100 Hz. Nothing is stored."""
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "the file is larger than 10 MB")
    return {"signal": _rounded(standardise_upload(_read_csv(content), sampling_rate), 4)}


def _read_csv(content: bytes) -> np.ndarray:
    """Columns are matched by lead name when there is a header, and by position otherwise."""
    try:
        table = pd.read_csv(io.BytesIO(content), header=None, dtype=str)
        first = [str(value).strip().upper() for value in table.iloc[0]]
        wanted = [lead.upper() for lead in LEADS]
        if set(wanted) <= set(first):
            table = table.iloc[1:, [first.index(lead) for lead in wanted]]
        return table.astype(float).to_numpy()
    except (ValueError, IndexError, pd.errors.ParserError) as error:
        raise ValueError("the file is not a numeric CSV with one column per lead") from error


def _resolve(request: EcgRequest):
    trained = inference.load_trained(request.run_id)
    if request.record_id is not None:
        return trained, *inference.load_record(trained.cohort, request.record_id)
    if any(len(lead) != len(request.signal[0]) for lead in request.signal):
        raise ValueError("every lead must have the same number of samples")
    return trained, preprocess(np.array(request.signal)), None


@app.post("/api/predict")
def predict(request: EcgRequest) -> dict:
    """Classify one ECG and return calibrated probabilities with the signal the model saw."""
    trained, signal, label = _resolve(request)
    return {
        **inference.predict(trained, signal),
        "label": CLASSES[label] if label is not None else None,
        "signal": _rounded(signal),
    }


@app.post("/api/explain")
def explain(request: ExplainRequest) -> dict:
    """Explain one class score with Grad-CAM (time only) or SHAP (every lead and sample)."""
    trained, signal, _ = _resolve(request)
    hospital = request.background_hospital
    if request.record_id is not None:
        hospital = request.record_id.partition("-")[0]
    assert hospital in HOSPITALS
    result = inference.explain(trained, signal, request.target, request.method, hospital)
    for key, digits in (("relevance", 3), ("values", 5), ("leads", 4)):
        if result[key] is not None:
            result[key] = _rounded(result[key], digits)
    return {"method": request.method, "target": request.target, **result}
