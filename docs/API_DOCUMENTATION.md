# API

Start the API with `.venv\Scripts\python -m uvicorn backend.main:app --port 8000`. Interactive Swagger documentation is at <http://localhost:8000/docs>, and the OpenAPI schema is at `/openapi.json`.

There is no authentication. Errors have the form `{"detail": "..."}`: 404 for something unknown, 422 for invalid input, 409 when a run is already in progress, 413 for an oversized upload.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Version, device, prepared cohorts, class names |
| GET | `/api/cohorts/{cohort}` | Size and class counts for every hospital |
| GET | `/api/cohorts/{cohort}/records` | List held-out ECGs |
| GET | `/api/runs` | All experiments with headline scores |
| GET | `/api/runs/{run_id}` | Every round and the full evaluation |
| POST | `/api/runs` | Start a training run |
| GET | `/api/comparison` | Mean and standard deviation over seeds |
| POST | `/api/ecg/parse` | Convert a CSV to ten seconds at 100 Hz |
| POST | `/api/predict` | Classify one ECG |
| POST | `/api/explain` | Explain one class score |

## List held-out ECGs

`GET /api/cohorts/ptbxl-site/records?hospital=alpha&rhythm=AF&limit=2`

| Query | Required | Values |
| --- | --- | --- |
| `hospital` | yes | `alpha`, `beta`, `gamma`, `delta` |
| `rhythm` | no | `NSR`, `AF`, `TACHY`, `BRADY`, `SARRH` |
| `limit` | no | 1 to 200, default 50 |

```json
[{ "id": "alpha-59", "label": "AF" }, { "id": "alpha-85", "label": "AF" }]
```

## Start a training run

`POST /api/runs`. Only `cohort` is required.

```json
{ "cohort": "ptbxl-site", "model": "cnn", "strategy": "fedprox", "proximal_mu": 0.01, "rounds": 10 }
```

| Field | Default | Values |
| --- | --- | --- |
| `mode` | `federated` | `federated`, `centralized`, `local` (needs `hospital`) |
| `model` | `cnn` | `cnn`, `transformer` |
| `strategy` | `fedavg` | `fedavg`, `fedprox` |
| `proximal_mu` | 0.01 | 0 to 10 |
| `rounds` | 10 | 1 to 100 |
| `local_epochs` | 1 | 1 to 10 |
| `clip_norm`, `noise_multiplier` | 0 | 0 to 100, 0 to 10 |
| `seed` | 42 | |

The answer is `202` with `{"run_id": "fedprox-cnn-1a2b3c4d"}`. Poll `GET /api/runs/{run_id}` until `status` is `completed` or `failed`. The run appears there a few seconds after it starts. One run at a time can be started this way.

## Classify an ECG

`POST /api/predict` with either a held-out record or a signal of 12 leads × 1000 samples in mV at 100 Hz:

```json
{ "run_id": "fedavg-cnn-69837ec5", "record_id": "alpha-59" }
```

Response, shortened:

```json
{
  "predicted": "AF",
  "confidence": 0.9938,
  "probabilities": { "NSR": 0.0046, "AF": 0.9938, "TACHY": 0.0004, "BRADY": 0.0003, "SARRH": 0.001 },
  "temperature": 1.2311,
  "label": "AF",
  "signal": [[-0.007, -0.09, "..."], "..."]
}
```

`label` is `null` for a signal you supply. `signal` is the filtered ECG as the model sees it. Run ids are random, so yours will differ.

## Explain a class score

`POST /api/explain` takes the same fields as `/api/predict`, plus:

| Field | Values |
| --- | --- |
| `target` | Rhythm to explain, required |
| `method` | `gradcam` (default) or `shap` |
| `background_hospital` | Source of the SHAP background for a supplied signal, default `alpha` |

| Response field | Grad-CAM | SHAP |
| --- | --- | --- |
| `relevance` | 1000 values, 0 to 1 | Absolute values summed over leads, smoothed, 0 to 1 |
| `values` | `null` | 12 × 1000 signed attributions |
| `leads` | `null` | Share of attribution in each lead |
| `regions` | `[{start, end, share}]`, in seconds | Same |
| `logit`, `baseline`, `residual` | absent | Additivity check |

## Convert a CSV

`POST /api/ecg/parse` as a multipart form with `file` and `sampling_rate` (50 to 2000 Hz, default 500). Use one column per lead, either with lead names as a header in any order or without a header in the standard order. The response is `{"signal": [...]}`, ready for `/api/predict`. The file is not stored.
