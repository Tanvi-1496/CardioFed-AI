# CardioFed AI

**Collaborative Healthcare Intelligence. Decentralized Patient Data.**

Privacy-preserving ECG arrhythmia classification using federated learning across simulated hospitals.

> **Status: under active development.** This README grows with the code and lists only what exists.

## Implemented so far

- Resumable PTB-XL download that fetches only the 100 Hz recordings
- Rhythm-label mapping, band-pass filtering and per-record normalisation
- Patient-level partitioning into four hospitals (by recording site, Dirichlet label skew, or IID)
- Patient-safe train, validation and test splits, with a separate folder for each hospital
- A synthetic ECG generator for tests (not a source of results)

## Set up (Windows PowerShell)

```powershell
git clone https://github.com/Tanvi-1496/CardioFed-AI.git
cd CardioFed-AI
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Licence

Code: [MIT](LICENSE). PTB-XL is licensed separately under CC BY 4.0 and is not included here.
