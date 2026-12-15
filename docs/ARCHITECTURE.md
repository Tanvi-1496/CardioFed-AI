# Architecture

CardioFed AI is one Python package (`cardiofed`), a thin HTTP API (`backend`) and a React dashboard (`frontend`). Everything runs on a single machine. Hospitals are simulated, but the boundary between them is enforced in code and covered by tests.

```mermaid
flowchart LR
  raw[(PTB-XL, 100 Hz)] --> prep[prepare<br/>label, filter, split, partition]
  prep --> folders[(One folder per hospital)]
  folders --> clients[Flower ClientApp<br/>one context per hospital]
  clients <-->|weights and counts| server[FedAvg or FedProx]
  server --> model[(model.pt)]
  server --> db[(SQLite: settings and metrics)]
  model --> api[FastAPI]
  db --> api
  folders -->|held-out test ECGs| api
  api --> ui[React dashboard]
```

## Modules

| Module | Responsibility |
| --- | --- |
| `cardiofed/constants.py` | Signal shape, rhythm classes, label mapping, hospital names |
| `cardiofed/data/` | Read PTB-XL, filter signals, assign patients to hospitals, write and open hospital folders, generate synthetic ECGs |
| `cardiofed/models/` | `ECGConvNet` and `ECGTransformer`, both with `features()` and `classify()` |
| `cardiofed/training.py` | The local training loop, used by hospitals and by the centralised baseline |
| `cardiofed/federated/client.py` | The Flower `ClientApp` that runs in each hospital |
| `cardiofed/federated/grid.py` | In-process delivery of Flower messages |
| `cardiofed/federated/server.py` | Strategy set-up, metric aggregation, choice of the best round |
| `cardiofed/federated/privacy.py` | Update clipping, Gaussian noise and the epsilon calculation |
| `cardiofed/evaluation/` | Metrics, reliability bins, bootstrap interval, temperature scaling |
| `cardiofed/explain/` | Grad-CAM, SHAP and extraction of relevant time windows |
| `cardiofed/runner.py` | One experiment from training to recorded test result |
| `cardiofed/tracking.py` | SQLite tables `runs` and `rounds` |
| `cardiofed/reporting.py` | Mean and standard deviation over seeds |
| `cardiofed/inference.py` | Load a trained model, then predict and explain one ECG |
| `backend/` | Endpoints, request validation and background training jobs |

## Design decisions

**An in-process Flower grid.** Flower's simulation engine depends on Ray, and Flower 1.46 does not install Ray on Windows with Python 3.13 or later. Flower strategies talk to an abstract `Grid`, so `InProcessGrid` delivers their messages to the `ClientApp` directly, one hospital at a time. FedAvg, FedProx, the message types and the client interface are Flower's. The cost is that hospitals train in turn and share one process. The grid also sets Flower's internal task identity, which is not public API, so `requirements.txt` pins Flower to 1.46.x.

**Failures are loud.** When no hospital returns a usable reply, Flower logs the problem and keeps the old weights. `FederatedServer` raises an error instead, and also stops if any single hospital is missing. A run therefore never reports a score for a round in which some hospitals did not take part.

**One training loop.** The centralised baseline and the hospitals call the same `train_round`, with the same learning-rate schedule. Differences between their scores come from federation, not from different training code. One difference remains: the centralised run keeps its AdamW state between rounds, while hospitals start each round with a fresh optimiser.

**GroupNorm, not BatchNorm.** BatchNorm keeps running statistics that differ between hospitals, and averaging them can harm non-IID training (Hsieh et al., 2020). A test checks that neither model holds any state besides its trainable parameters.

**SQLite for tracking.** It needs no server, and runs started from the command line appear in the dashboard straight away.

## Data that must not be committed

`data/` and `artifacts/` are ignored by Git, as are model files, databases and `.env`. See [PRIVACY_AND_SECURITY.md](PRIVACY_AND_SECURITY.md).
