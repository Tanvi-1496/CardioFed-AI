# Privacy and security

Federated learning keeps recordings where they are. That reduces exposure, but **it does not guarantee privacy**. Model weights can reveal whether a record was used for training, and gradients can sometimes be inverted to reconstruct inputs.

## What crosses the hospital boundary

| Sent by a hospital | When | Purpose |
| --- | --- | --- |
| Model weights | Every round | Averaging |
| Number of training ECGs | Every round | Averaging weight |
| Mean training loss, size of the update | Every round | Monitoring |
| Validation confusion matrix, 25 counts | Every round | Choosing the best round |
| Validation loss at 101 temperatures | Every round | Calibration |

Signals, individual labels, individual predictions and pseudonyms are never sent. Two tests enforce this: one intercepts every reply and checks its exact contents, and the other checks that a client opens only its own hospital's folder.

Small counts can be sensitive. With few patients, a confusion matrix may say something about one person. The counts carry no noise.

## Identifiers

PTB-XL is already de-identified. `prepare` replaces its patient numbers with keyed hashes and discards the key. The API lists held-out ECGs by position, such as `alpha-59`, with their label only.

## Clipping and noise

Both are off by default and run inside the hospital:

1. The update is shortened to an L2 norm of at most `clip_norm`.
2. Gaussian noise with standard deviation `noise_multiplier × clip_norm` is added to every weight.

```powershell
.venv\Scripts\python -m cardiofed train --clip-norm 2 --noise-multiplier 0.01
```

### What epsilon means here

`hospital_level_epsilon` reports (ε, δ)-differential privacy at δ = 10⁻⁵ for **a hospital's whole contribution**. Replacing all of a hospital's data moves its clipped update by at most twice the clipping norm. Each round is then 2/σ²-zCDP for noise multiplier σ, rounds add up, and ρ-zCDP implies ε = ρ + 2√(ρ ln(1/δ)) (Bun and Steinke, 2016).

- It covers the weights only. Losses, update sizes, confusion matrices and temperature losses are sent without noise, so the **complete protocol has no formal guarantee**.
- With only four hospitals there is no crowd to hide in. In our experiments, every noise level that kept the model useful had an epsilon above 600,000, which is no protection, and noise for an epsilon near 10 left a model that only answers "normal". [EXPERIMENTS.md](EXPERIMENTS.md) has the numbers.
- Patient-level privacy would need DP-SGD in each hospital. It is not implemented.

## Not implemented

| Missing | Consequence |
| --- | --- |
| Secure aggregation | The server sees each hospital's weights separately |
| Transport encryption and authentication | None is needed in one process. A real deployment needs both. |
| Defence against malicious hospitals | One bad update can spoil the global model |
| Separation by process or machine | Hospitals are separated by folders and code paths, not by the operating system |

## The dashboard and the API

- The API has **no authentication**. Run it on a trusted machine. The documented commands and the Docker set-up bind to `127.0.0.1` only.
- The dashboard is a research view. It can open held-out ECGs from every hospital, which a real network would not allow.
- Uploaded CSV files are read in memory, limited to 10 MB, and never written to disk.
- `CARDIOFED_ALLOW_TRAINING=false` blocks starting runs over HTTP.
- Run, cohort and record names are validated before they become part of a path. Checkpoints are loaded with `weights_only=True`.

## Repository

`.gitignore` excludes `data/`, `artifacts/`, `.env`, databases, arrays and model files. No part of the project needs a password or key.

Reference: Bun and Steinke (2016), *Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds*. [arXiv:1605.02065](https://arxiv.org/abs/1605.02065)
