# Testing

```powershell
.venv\Scripts\python -m pytest              # Python tests
.venv\Scripts\python -m ruff check .        # lint
npm run build --prefix frontend             # type check and build the dashboard
```

The tests use pytest and synthetic ECGs in temporary folders. They need no download, no GPU and no running server, and they do not touch `data/` or `artifacts/`.

## Last full run

| Collected | Passed | Failed | Skipped |
| ---: | ---: | ---: | ---: |
| 61 | 61 | 0 | 0 |

Run on 15 December 2026 with Python 3.14.8, PyTorch 2.14.1 and an NVIDIA GPU on Windows 11. There is one known warning, a deprecation notice about `httpx` from Starlette's test client.

## What is covered

| File | Tests | Covers |
| --- | ---: | --- |
| `test_data.py` | 19 | Label mapping, filtering, resampling, patient-level partitions and splits, pseudonyms, safe names |
| `test_models.py` | 8 | Shapes, class weights, learning-rate schedule, learning, FedProx term, invalid settings |
| `test_evaluation.py` | 5 | Agreement with scikit-learn, summed against pooled metrics, calibration, bootstrap |
| `test_federated.py` | 14 | FedAvg average, contents of every message, hospital isolation, failing hospitals, FedProx, clipping, noise, epsilon, every training mode, repeatability |
| `test_explain.py` | 5 | Known correct explanations, both methods on both models |
| `test_api.py` | 10 | Every endpoint, uploads, invalid input, starting and blocking training runs |

Tests worth knowing about:

- **Privacy boundary.** `test_replies_hold_only_weights_and_aggregates` intercepts all replies and compares their keys and shapes with an allow list.
- **Correct averaging.** `test_fedavg_is_the_size_weighted_mean_of_hospital_models` recomputes the global model from those replies.
- **No silent failure.** Flower skips aggregation without an error when no reply is usable. Two tests check that a run stops instead.

## Checked by hand

- All dashboard pages in a browser with models trained on PTB-XL, in light and dark mode and at phone width
- CSV upload through the dashboard
- Docker Compose from a clean clone: prepare, train, predict, explain, and start a run through nginx
- The README steps on Windows from a fresh GitHub clone, with CPU PyTorch and synthetic data: `setup.ps1`, the test suite, prepare, three training rounds, and `start.ps1` serving the dashboard and API

## Known gaps

- The dashboard has no automated tests.
- The PTB-XL reader and the download script are not in the test suite. They were run in full on the real archive.
- GPU training is repeatable only approximately. Scores for the same seed can differ slightly between runs and machines.
- No load, security or accessibility audit was done.
