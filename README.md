<div align="center">

# CardioFed AI

**Collaborative Healthcare Intelligence. Decentralized Patient Data.**

Privacy-preserving ECG arrhythmia classification using federated learning across simulated hospitals,<br/>with 1D CNNs, Transformers, Flower, model calibration, Grad-CAM and SHAP explainability.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-1.46-F2B705)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-20232A?logo=react)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![Licence: MIT](https://img.shields.io/badge/Licence-MIT-0f4a96)](LICENSE)

[Results](#results) · [Quick start](#installation-and-setup) · [Architecture](#system-architecture) · [Screenshots](#application-screenshots) · [Documentation](#documentation)

</div>

![Overview page of the dashboard](docs/screenshots/overview.png)

> [!WARNING]
> This is a research prototype. It has no clinical validation, is not a medical device, and must not be used for diagnosis or treatment.

## Project overview

CardioFed AI trains a classifier that recognises five heart rhythms in a 12-lead, ten-second ECG. Four simulated hospitals train it together. Each keeps its recordings in a folder that only its own client opens, and sends back model weights and summary counts.

**Why ECG rhythm?** Arrhythmias such as atrial fibrillation raise the risk of stroke, and the ECG is the standard way to find them. Automated reading can help with volume, provided that the model works across hospitals and says how sure it is.

**Why federated learning?** One hospital rarely has enough examples of rare rhythms, and often cannot share patient recordings. Federated learning moves the model to the data instead.

**What is technically interesting here**

- Hospitals follow the **real recording sites** in PTB-XL, so their differences are genuine rather than simulated.
- The server selects and calibrates the model from **summed counts and losses alone**, and still gets exactly the result that pooled validation data would give.
- The centralised baseline runs the **same training code**, and results are reported over three seeds.
- Tests intercept every message that leaves a hospital and check its exact contents.

## Problem statement

| Challenge | How this project addresses it |
| --- | --- |
| **Privacy.** Recordings are sensitive. | Signals and labels stay in the hospital folder. Optional clipping and noise are applied before sending. |
| **Data silos.** Hospitals cannot pool data. | Flower coordinates training over weights only. |
| **Non-IID data.** Hospitals differ in size and rhythm mix. | Three partitions, FedAvg and FedProx, GroupNorm instead of BatchNorm. |
| **Different populations.** A model may suit only large hospitals. | Scores are reported for each hospital, next to models trained by one hospital alone. |
| **Generalisation.** Repeated patients inflate scores. | Splits are by patient, and confidence intervals resample patients. |
| **Trust.** A bare label is not enough. | Calibrated probabilities, Grad-CAM and SHAP. |

## Key features

| Area | Implemented |
| --- | --- |
| Data | PTB-XL download of the 100 Hz half only, resumable and checksummed; band-pass filter; per-recording normalisation |
| Hospitals | Four hospitals; patient-level partition by recording site, Dirichlet skew or IID |
| Models | Residual 1D CNN; Transformer encoder |
| Federation | Flower strategies FedAvg and FedProx; best round chosen from aggregated counts |
| Baselines | Centralised training; training in one hospital alone |
| Evaluation | Accuracy, precision, recall, specificity, macro F1, ROC-AUC, Brier score, ECE, patient bootstrap |
| Calibration | Temperature scaling fitted without pooling data |
| Explainability | 1D Grad-CAM; SHAP for every lead and sample |
| Privacy settings | Update clipping and Gaussian noise, with the epsilon they give |
| Application | FastAPI service; React dashboard with live training progress and CSV upload |
| Tracking | SQLite database of settings, rounds and scores |
| Deployment | Docker Compose, CPU only |

Secure aggregation, patient-level differential privacy and networked hospitals are **not** implemented.

## System architecture

```mermaid
flowchart TB
  subgraph Hospitals["Hospitals: raw ECGs never leave these boxes"]
    direction LR
    subgraph A["Hospital Alpha"]
      DA[(Local ECGs)] --> TA[Local training]
    end
    subgraph B["Hospital Beta"]
      DB[(Local ECGs)] --> TB[Local training]
    end
    subgraph C["Hospital Gamma"]
      DC[(Local ECGs)] --> TC[Local training]
    end
    subgraph D["Hospital Delta"]
      DD[(Local ECGs)] --> TD[Local training]
    end
  end
  TA & TB & TC & TD -- "model weights and summary counts" --> S["Federated server<br/>FedAvg or FedProx"]
  S -. "global model, every round" .-> TA & TB & TC & TD
  S --> G[Best global model]
  G --> E[Evaluation] --> K[Calibration] --> X[Grad-CAM and SHAP] --> UI[FastAPI and React dashboard]
```

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Federated learning workflow

1. **Prepare.** Map labels, filter and normalise the ECGs.
2. **Partition.** Assign each patient to one hospital and one split.
3. **Initialise.** The server creates the global model.
4. **Distribute.** Every hospital receives the global weights.
5. **Train locally.** Each hospital trains on its own ECGs.
6. **Collect.** Hospitals return weights and summary numbers.
7. **Aggregate.** The server averages the weights by number of ECGs.
8. **Redistribute and validate.** Hospitals score the new model and return counts.
9. **Repeat** for 30 rounds and keep the best round.
10. **Evaluate.** Calibrate the best model and score it on held-out patients.

**FedAvg** takes the average of the hospitals' weights, in proportion to their number of training ECGs.

**FedProx** averages in the same way but adds (µ/2)·‖w − w<sub>global</sub>‖² to each hospital's loss. This keeps hospitals with unusual data from drifting too far from the shared model.

Formulas and settings are in [docs/FEDERATED_LEARNING.md](docs/FEDERATED_LEARNING.md).

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 or later (developed on 3.14), TypeScript |
| Deep learning | PyTorch |
| Federated learning | Flower 1.46, with an in-process grid that also works on Windows |
| Signals and data | SciPy, WFDB, NumPy, Pandas |
| Metrics | Scikit-learn |
| Explainability | SHAP, and Grad-CAM implemented here |
| API | FastAPI, Uvicorn, Pydantic |
| Dashboard | React, Vite, Recharts, custom SVG for the ECG |
| Database | SQLite |
| Deployment | Docker Compose, nginx |
| Quality | pytest, Ruff |

## Dataset and preprocessing

| | |
| --- | --- |
| Source | [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) on PhysioNet, licensed **CC BY 4.0**. Not included in this repository. |
| Signals | 12 leads, 10 seconds, 100 Hz |
| Used here | 20,452 ECGs from 17,868 patients with exactly one mapped rhythm |
| Splits | By patient: 16,365 for training, 2,045 for validation, 2,042 for testing |
| Preprocessing | 0.5–40 Hz band-pass, then mean and standard deviation of each lead in each recording |
| Imbalance | Square-root inverse-frequency class weights, computed by each hospital |

| Class | Rhythm | ECGs |
| --- | --- | ---: |
| `NSR` | Normal sinus rhythm | 16,687 |
| `AF` | Atrial fibrillation or flutter | 1,537 |
| `TACHY` | Supraventricular or sinus tachycardia | 834 |
| `SARRH` | Sinus arrhythmia | 765 |
| `BRADY` | Sinus bradycardia | 629 |

Training ECGs in each hospital, by recording site:

| Alpha | Beta | Gamma | Delta |
| ---: | ---: | ---: | ---: |
| 7,473 | 4,761 | 3,225 | 906 |

A generator for **synthetic** ECGs exists for tests only. No result below uses it. Details are in [docs/DATASET_AND_PREPROCESSING.md](docs/DATASET_AND_PREPROCESSING.md).

## Machine learning models

Both models map `(12 leads, 1000 samples)` to five rhythm scores.

| | 1D CNN | Transformer |
| --- | --- | --- |
| Input step | Convolution over all leads | One token for every 100 ms, plus sinusoidal positions |
| Body | Four residual convolution blocks | Four encoder blocks with 4-head self-attention |
| Normalisation | GroupNorm | LayerNorm |
| Head | Mean over time, linear layer | Mean over time, linear layer |
| Parameters | 607,941 | 409,445 |

Layer tables are in [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md).

## Results

Test scores on 2,042 held-out ECGs from 1,781 patients. Values are the mean ± standard deviation over three seeds, with hospitals formed by recording site.

| Training | Model | Accuracy | Macro F1 | ROC-AUC | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Centralised | 1D CNN | 0.920 ± 0.003 | **0.788 ± 0.003** | 0.973 ± 0.004 | 0.121 ± 0.005 | 0.015 ± 0.003 |
| FedAvg | 1D CNN | 0.914 ± 0.002 | **0.783 ± 0.006** | 0.971 ± 0.001 | 0.122 ± 0.001 | 0.021 ± 0.003 |
| FedProx, µ = 0.01 | 1D CNN | 0.912 ± 0.003 | 0.779 ± 0.001 | 0.971 ± 0.001 | 0.125 ± 0.002 | 0.022 ± 0.004 |
| FedProx, µ = 0.1 | 1D CNN | 0.906 ± 0.007 | 0.771 ± 0.006 | 0.969 ± 0.001 | 0.134 ± 0.008 | 0.023 ± 0.001 |
| Centralised | Transformer | 0.866 ± 0.022 | 0.635 ± 0.012 | 0.910 ± 0.001 | 0.215 ± 0.026 | 0.032 ± 0.002 |
| FedAvg | Transformer | 0.885 ± 0.001 | 0.643 ± 0.012 | 0.902 ± 0.002 | 0.207 ± 0.004 | 0.061 ± 0.008 |
| FedProx, µ = 0.01 | Transformer | 0.887 ± 0.006 | 0.627 ± 0.003 | 0.897 ± 0.006 | 0.203 ± 0.002 | 0.062 ± 0.004 |

What one hospital achieves alone, on the same test set:

| Trained in | Alpha | Beta | Gamma | Delta | FedAvg, all four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training ECGs | 7,473 | 4,761 | 3,225 | 906 | 16,365 |
| Macro F1 | 0.771 | 0.773 | 0.678 | 0.602 | **0.783** |

**What this shows**

- FedAvg comes within 0.005 macro F1 of centralised training. The 95% interval of a single model is about ±0.03, so the two cannot be told apart on this test set.
- The small hospitals gain most: +0.18 for Delta and +0.11 for Gamma. For Alpha and Beta the gain is about 0.01, which is within the noise.
- FedProx did **not** help here, and the larger µ was slightly worse.
- The Transformer is clearly weaker than the CNN. Neither was tuned.
- Atrial fibrillation and tachycardia are recognised well (F1 about 0.91). Bradycardia (0.65) and sinus arrhythmia (0.50) are not.
- Noise strong enough for an epsilon near 10 reduces the model to guessing "normal".

Protocol, all 20 configurations and caveats are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### How to read the metrics

| Metric | Meaning |
| --- | --- |
| Accuracy | Share of correct predictions. Always answering "normal" already gives 81.6% on this test set. |
| Precision | Of the ECGs given a label, the share that truly have it |
| Recall, or sensitivity | Of the ECGs with a rhythm, the share that were found |
| Specificity | Of the ECGs without a rhythm, the share correctly ruled out |
| **Macro F1** | Balance of precision and recall, averaged so that every rhythm counts equally. The main metric here. |
| ROC-AUC | How well scores rank ECGs with a rhythm above those without it |
| Brier score | Squared error of the probabilities. Lower is better. |
| ECE | Average gap between confidence and accuracy. Lower is better. |

## Explainable AI

- **Grad-CAM** shows *when* the evidence for a rhythm occurs. All leads share one map.
- **SHAP** gives every lead and sample a signed value: for or against the rhythm.
- Both are drawn on the ECG, for any rhythm you select, with a list of the most relevant time windows and leads.

Explanations describe the model, not the patient. No cardiologist has reviewed them. See [docs/EXPLAINABLE_AI.md](docs/EXPLAINABLE_AI.md).

## Privacy and security

- **Stays in the hospital:** signals, labels, predictions for single ECGs, patient pseudonyms.
- **Leaves the hospital:** weights, number of ECGs, mean loss, update size, a confusion matrix, and losses at fixed temperatures.

**Federated learning alone does not guarantee privacy.** Weights can leak information about training data. Clipping and noise are available, but with four hospitals, noise that gives a meaningful guarantee destroys the model. Hospitals run in one process, and the API has no authentication, so keep it on your own machine. See [docs/PRIVACY_AND_SECURITY.md](docs/PRIVACY_AND_SECURITY.md).

## Installation and setup

You need Windows with PowerShell, [Python 3.11 or later](https://www.python.org/downloads/), [Node.js 22 or later](https://nodejs.org/), Git, and about 5 GB of free space. An NVIDIA GPU is optional.

**1. Clone and install**

```powershell
git clone https://github.com/Tanvi-1496/CardioFed-AI.git
cd CardioFed-AI
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Add `-Gpu` to the last command if you have an NVIDIA GPU. The script creates `.venv` and installs the Python and dashboard packages.

No configuration is needed. The optional environment variables are listed in [.env.example](.env.example). They are read from the shell, for example `$env:CARDIOFED_ALLOW_TRAINING = "false"`. The SQLite database is created on first use.

**2. Get the data**

```powershell
.venv\Scripts\python scripts\download_ptbxl.py
.venv\Scripts\python -m cardiofed prepare --partition site iid dirichlet
```

The download is about 390 MB and can be interrupted and resumed. To try the code without it, use synthetic ECGs:

```powershell
.venv\Scripts\python -m cardiofed prepare --source synthetic
```

**3. Run a federated simulation**

```powershell
.venv\Scripts\python -m cardiofed train --strategy fedavg --model cnn --rounds 30
```

With synthetic data, add `--cohort synthetic-site`. Other options are `--strategy fedprox --proximal-mu 0.01`, `--mode centralized` and `--mode local --hospital delta`.

**4. Start the API and the dashboard**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

| Address | What |
| --- | --- |
| <http://localhost:5173> | Dashboard |
| <http://localhost:8000/docs> | Swagger documentation |

To reproduce every experiment in this README:

```powershell
.venv\Scripts\python -m cardiofed suite configs\ptbxl.yaml
.venv\Scripts\python -m scripts.report_results
```

## Docker setup

You need Docker with Compose. The images use the CPU build of PyTorch.

```powershell
docker compose build
docker compose run --rm api python -m cardiofed prepare --source synthetic
docker compose run --rm api python -m cardiofed suite configs/smoke.yaml
docker compose up -d
```

Then open <http://localhost:8080>. Stop everything with `docker compose down`.

| Service | Role | Address |
| --- | --- | --- |
| `api` | FastAPI, training and inference | <http://localhost:8000> |
| `web` | nginx with the built dashboard, forwards `/api` | <http://localhost:8080> |

`./data` and `./artifacts` are mounted into the API container, so datasets, models and the database survive a restart. `CARDIOFED_ALLOW_TRAINING=false` switches off training from the browser. On Linux, create both folders first and make them writable for user 1000.

## Application screenshots

All screenshots show the running application with models trained on PTB-XL. ECGs are de-identified PTB-XL recordings, CC BY 4.0.

| | |
| --- | --- |
| **Hospital network**<br/>![Hospital network](docs/screenshots/hospital-network.png) | **Federated training**<br/>![Federated training](docs/screenshots/federated-training.png) |
| **Grad-CAM**<br/>![Grad-CAM](docs/screenshots/grad-cam.png) | **SHAP**<br/>![SHAP](docs/screenshots/shap.png) |
| **ECG analysis**<br/>![ECG analysis](docs/screenshots/ecg-analysis.png) | **Model evaluation**<br/>![Model evaluation](docs/screenshots/model-evaluation.png) |
| **Privacy**<br/>![Privacy](docs/screenshots/privacy.png) | |

## API documentation

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Status, device, prepared cohorts |
| GET | `/api/cohorts/{cohort}` | Hospital sizes and class counts |
| GET | `/api/cohorts/{cohort}/records` | List held-out ECGs |
| GET, POST | `/api/runs` | List runs, or start one |
| GET | `/api/runs/{run_id}` | Every round and the full evaluation |
| GET | `/api/comparison` | Mean and standard deviation over seeds |
| POST | `/api/ecg/parse` | Convert a 12-lead CSV |
| POST | `/api/predict` | Classify one ECG |
| POST | `/api/explain` | Grad-CAM or SHAP for one rhythm |

```powershell
$body = @{ run_id = "<run id>"; record_id = "alpha-59" } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/api/predict -Method Post -ContentType application/json -Body $body
```

```json
{ "predicted": "AF", "confidence": 0.9938, "label": "AF", "probabilities": { "NSR": 0.0046, "AF": 0.9938, "...": 0 } }
```

Parameters and responses are in [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

## Project structure

```text
CardioFed-AI/
├── cardiofed/              Python package
│   ├── data/               PTB-XL reader, preprocessing, partitions, hospital folders, synthetic ECGs
│   ├── models/             1D CNN and Transformer
│   ├── federated/          Flower client, server, in-process grid, privacy
│   ├── evaluation/         Metrics and calibration
│   ├── explain/            Grad-CAM, SHAP, relevant windows
│   ├── training.py         Training loop shared by all modes
│   ├── runner.py           One experiment from start to finish
│   ├── tracking.py         SQLite experiment tracking
│   ├── reporting.py        Mean and deviation over seeds
│   ├── inference.py        Predict and explain one ECG
│   └── __main__.py         Command line
├── backend/                FastAPI service
├── frontend/               React dashboard
├── configs/                Experiment plans
├── scripts/                Download, setup, start, results export
├── tests/                  pytest suite
├── docker/                 Dockerfiles and nginx configuration
├── docs/                   Documentation, results and screenshots
├── docker-compose.yml
├── requirements.txt        requirements-dev.txt adds test tools
└── pyproject.toml
```

## Testing

```powershell
.venv\Scripts\python -m pytest
```

| Collected | Passed | Failed | Skipped |
| ---: | ---: | ---: | ---: |
| 61 | 61 | 0 | 0 |

Run on 15 December 2026 with Python 3.14.8, PyTorch 2.14.1 and an NVIDIA GPU on Windows 11. There is one known warning, a deprecation notice about `httpx` from Starlette's test client.

What the tests cover, and what they do not, is in [docs/TESTING.md](docs/TESTING.md).

## Limitations

- **Research prototype.** No clinical validation and no regulatory review.
- **Simulated network.** Hospitals run one after another in one process. There is no network, encryption or drop-out.
- **One dataset.** All ECGs come from PTB-XL, recorded with one manufacturer's devices. No external test set was used.
- **Few rare rhythms.** The test set has 63 bradycardia and 76 sinus arrhythmia ECGs, and some hospitals have fewer than five of a class. Scores for single hospitals are uncertain.
- **No tuning.** Architectures and hyperparameters were chosen once.
- **Explanations** were not checked by experts or tested for faithfulness on real ECGs.
- **Privacy.** There is no useful formal guarantee with four hospitals.

## Future enhancements

- Secure aggregation, so that the server sees only the sum of updates
- Patient-level differential privacy with DP-SGD
- More hospitals and partial participation
- Methods for non-IID data, such as SCAFFOLD or personalised heads
- ECG architectures pre-trained on larger collections
- External validation on a second dataset
- Networked deployment with Flower SuperLink and SuperNodes

## Documentation

| Document | Content |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | Modules and design decisions |
| [Federated learning](docs/FEDERATED_LEARNING.md) | Rounds, strategies, partitions |
| [Dataset and preprocessing](docs/DATASET_AND_PREPROCESSING.md) | Labels, splits, signal conditioning |
| [Models](docs/MODEL_DOCUMENTATION.md) | Layers, training, calibration |
| [Explainable AI](docs/EXPLAINABLE_AI.md) | Grad-CAM and SHAP |
| [Privacy and security](docs/PRIVACY_AND_SECURITY.md) | What is shared, what is protected |
| [Experiments](docs/EXPERIMENTS.md) | Protocol and all results |
| [API](docs/API_DOCUMENTATION.md) | Endpoints |
| [Testing](docs/TESTING.md) | Test suite and known gaps |

## Licence and acknowledgements

The code is released under the [MIT License](LICENSE). PTB-XL has its own licence, CC BY 4.0, and must be credited when used.

- **PTB-XL:** Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W. and Schaeffter, T. (2020). *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data 7, 154. [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6)
- **PhysioNet:** Goldberger, A. L. et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), e215–e220.
- **FedAvg:** McMahan et al. (2017), [arXiv:1602.05629](https://arxiv.org/abs/1602.05629) · **FedProx:** Li et al. (2020), [arXiv:1812.06127](https://arxiv.org/abs/1812.06127) · **Flower:** Beutel et al. (2020), [arXiv:2007.14390](https://arxiv.org/abs/2007.14390)
- **Grad-CAM:** Selvaraju et al. (2017), [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) · **SHAP:** Lundberg and Lee (2017), [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) · **Temperature scaling:** Guo et al. (2017), [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)

Built with PyTorch, Flower, SHAP, FastAPI, React and Recharts.
