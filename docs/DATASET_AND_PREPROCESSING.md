# Dataset and preprocessing

## Source

| | |
| --- | --- |
| Dataset | [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), published on PhysioNet |
| Licence | Creative Commons Attribution 4.0. Reuse is allowed with attribution. |
| Size | 21,799 ECGs from 18,869 patients |
| Recording | 12 leads, 10 seconds, amplitudes in mV |
| Sampling | Available at 500 Hz and 100 Hz. This project uses **100 Hz**. |
| Format | WFDB (`.hea` and `.dat`), with labels in `ptbxl_database.csv` |

The dataset is not part of this repository. `scripts/download_ptbxl.py` fetches only the metadata and the 100 Hz waveforms from PhysioNet's public S3 mirror. It uses byte ranges of the official archive, resumes after interruptions, and checks every file against its CRC-32.

## Labels

PTB-XL annotates ECGs with SCP-ECG statements. Only the rhythm statements are used here.

| Class | Meaning | SCP codes | ECGs |
| --- | --- | --- | ---: |
| `NSR` | Normal sinus rhythm | `SR` | 16,687 |
| `AF` | Atrial fibrillation or flutter | `AFIB`, `AFLT` | 1,537 |
| `TACHY` | Supraventricular or sinus tachycardia | `STACH`, `SVTAC`, `PSVT` | 834 |
| `SARRH` | Sinus arrhythmia | `SARRH` | 765 |
| `BRADY` | Sinus bradycardia | `SBRAD` | 629 |

This leaves **20,452 ECGs from 17,868 patients**. The other 1,347 are left out:

- 769 have no rhythm statement.
- 552 carry a rhythm without a class here: paced (`PACE`), supraventricular arrhythmia (`SVARR`), bigeminy (`BIGU`) or trigeminy (`TRIGU`).
- 26 have statements that map to two different classes.

`NSR` describes the rhythm only. Such an ECG can still show an infarction or another abnormality.

## Splits

PTB-XL assigns every patient to one of ten folds. Following the dataset authors' recommendation, folds 1–8 are for training, fold 9 for validation and fold 10 for testing. `build_cohort` refuses to continue if a patient appears in two splits.

| Split | ECGs | Patients | NSR | AF | TACHY | BRADY | SARRH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 16,365 | 14,260 | 13,354 | 1,231 | 664 | 503 | 613 |
| Validation | 2,045 | 1,827 | 1,667 | 153 | 86 | 63 | 76 |
| Test | 2,042 | 1,781 | 1,666 | 153 | 84 | 63 | 76 |

Counts for each hospital and partition are in [results/TABLES.md](results/TABLES.md).

## Preprocessing

The same function runs at training time and at inference time ([`preprocessing.py`](../cardiofed/data/preprocessing.py)).

1. Order the leads as I, II, III, aVR, aVL, aVF, V1–V6.
2. Apply a third-order Butterworth band-pass filter from 0.5 to 40 Hz, forwards and backwards so that waves do not shift in time. This removes baseline wander and mains interference.
3. Subtract the mean of each lead and divide by its standard deviation, using that recording only. A flat lead stays at zero.
4. Clip to ±10 standard deviations.

The result is a `float32` array of shape `(12, 1000)`.

Step 3 uses no statistics from other recordings, so nothing leaks between splits or hospitals. It also discards absolute voltage. That suits rhythm classification but would be wrong for voltage-based diagnoses such as hypertrophy.

## Class imbalance

Normal rhythm makes up 82% of the data. The loss weights each class by the inverse **square root** of its frequency. Every hospital computes the weights from its own labels, so no label counts are shared for this purpose. Macro averages treat all rhythms equally in the evaluation.

## Hospital folders

```text
data/processed/ptbxl-site/
├── manifest.json            sizes and class counts, no ECGs
├── alpha/
│   ├── train_signals.npy    (records, 12, 1000), float32
│   ├── train_labels.npy
│   ├── train_patients.npy   pseudonyms
│   └── val_*, test_*
├── beta/
├── gamma/
└── delta/
```

Patient identifiers are replaced by keyed BLAKE2b hashes. The key is random and never stored. The pseudonyms only serve to check the splits and to resample by patient in the bootstrap.

## Synthetic ECGs

`--source synthetic` generates simple artificial ECGs from Gaussian waves with rhythm-dependent timing. Tests and the smoke configuration use them so that the code can run without a download. They are **not** physiologically realistic, every result based on them is marked `synthetic`, and none is reported as a finding.

## Limitations

- The ECGs were collected between October 1989 and June 1996 with devices from one manufacturer, Schiller AG, [according to PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/). Results may not carry over to other populations or devices. The recording dates in the metadata are shifted to protect patients.
- Sinus arrhythmia, sinus bradycardia and normal rhythm are partly a matter of thresholds, so their labels overlap.
- Ten seconds is too short to catch intermittent arrhythmias.

## Citation

- Wagner et al. (2020), *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data 7, 154. [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6)
- Wagner et al. (2022), *PTB-XL (version 1.0.3)*, PhysioNet. [doi:10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45)
- Goldberger et al. (2000), *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101(23), e215–e220.
