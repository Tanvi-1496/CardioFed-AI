# Experiments

All numbers come from 60 recorded runs: 20 configurations with seeds 42, 43 and 44. The plan is [`configs/ptbxl.yaml`](../configs/ptbxl.yaml). [results/TABLES.md](results/TABLES.md) and [results/ptbxl.json](results/ptbxl.json) are generated from the tracking database, including every metric, rhythm and hospital.

```powershell
.venv\Scripts\python -m cardiofed suite configs\ptbxl.yaml
.venv\Scripts\python -m scripts.report_results
```

## Protocol

- **Data.** PTB-XL at 100 Hz, five rhythm classes, folds 1–8 for training, 9 for validation, 10 for testing.
- **Budget.** 30 rounds with one local epoch. Centralised and local runs get 30 epochs, so every ECG is seen equally often.
- **Selection.** The round with the best validation macro F1. The temperature is fitted on the same validation data.
- **Test.** Every model is scored once on all 2,042 test ECGs from the four hospitals.
- **Uncertainty.** Tables show the standard deviation over seeds, which reflects training randomness only. A bootstrap over patients, stored with each run, reflects the limited test set. It is wider: about ±0.03 for macro F1.
- **Hardware.** One NVIDIA RTX 5050 laptop GPU, PyTorch 2.14.1, Flower 1.46.0. A federated CNN run takes about 80 seconds.

No hyperparameter was tuned. The stronger noise levels (0.1, 1 and 6) were added after the first results showed that 0.01 had little effect. Everything that was run is reported.

![Macro F1 for each configuration](results/macro-f1.png)

## Centralised against federated

| Training | 1D CNN | Transformer |
| --- | ---: | ---: |
| Centralised | 0.788 ± 0.003 | 0.635 ± 0.012 |
| FedAvg | 0.783 ± 0.006 | 0.643 ± 0.012 |
| FedProx, µ = 0.01 | 0.779 ± 0.001 | 0.627 ± 0.003 |
| FedProx, µ = 0.1 | 0.771 ± 0.006 | not run |

Macro F1 on the recording-site partition. FedAvg is slightly below centralised training with the CNN and slightly above it with the Transformer. Both gaps are far smaller than the patient-level uncertainty.

FedProx scored below FedAvg in every comparison. With one local epoch, hospitals drift little, so the proximal term may have had little to correct while slowing learning. That explanation was not tested.

## Federated against one hospital alone

| Trained in | Training ECGs | Macro F1, all test ECGs | Macro F1, own test ECGs | FedAvg on those same ECGs |
| --- | ---: | ---: | ---: | ---: |
| Alpha | 7,473 | 0.771 ± 0.005 | 0.901 ± 0.009 | 0.901 ± 0.004 |
| Beta | 4,761 | 0.773 ± 0.013 | 0.815 ± 0.013 | 0.790 ± 0.010 |
| Gamma | 3,225 | 0.678 ± 0.004 | 0.669 ± 0.006 | 0.721 ± 0.004 |
| Delta | 906 | 0.602 ± 0.033 | 0.552 ± 0.040 | 0.711 ± 0.046 |

Gamma and Delta benefit clearly, also on their own patients. Alpha gains nothing on its own patients, and Beta does slightly worse with the shared model. Federation is not automatically in every hospital's interest. Single-hospital scores rest on few arrhythmias: Delta's test set has only 2 to 17 ECGs of each abnormal rhythm.

## Rhythms

| Training (1D CNN) | NSR | AF | TACHY | BRADY | SARRH |
| --- | ---: | ---: | ---: | ---: | ---: |
| Centralised | 0.954 | 0.916 | 0.904 | 0.635 | 0.530 |
| FedAvg | 0.950 | 0.913 | 0.906 | 0.649 | 0.497 |

F1 for each class. Nearly all errors on bradycardia and sinus arrhythmia are confusions with normal rhythm, whose definition borders on both.

## Partition

| Partition (1D CNN) | FedAvg | FedProx, µ = 0.1 |
| --- | ---: | ---: |
| Recording site | 0.783 ± 0.006 | 0.771 ± 0.006 |
| Dirichlet, α = 0.5 | 0.777 ± 0.007 | 0.755 ± 0.011 |
| IID | 0.766 ± 0.006 | not run |

Skewed partitions did not hurt. The IID partition even scored lowest, against the usual expectation. The differences are small compared with the patient-level uncertainty, and each partition was drawn only once, so this should not be read as an advantage of skewed data.

## Calibration

Temperature scaling lowered the ECE of the centralised CNN from 0.026 to 0.015 and of the FedAvg CNN from 0.038 to 0.021. It does not always help. ECE rose slightly for the FedAvg Transformer (0.057 to 0.061) and for FedAvg on the IID partition (0.016 to 0.022). One temperature minimises the validation loss, not the ECE, and cannot correct errors that differ between classes.

## Clipping and noise

| FedAvg, 1D CNN, clipping norm 2 | Accuracy | Macro F1 | Epsilon |
| --- | ---: | ---: | ---: |
| No clipping, no noise | 0.914 | 0.783 ± 0.006 | none |
| Clipping only | 0.909 | 0.775 ± 0.002 | none |
| Noise multiplier 0.001 | 0.909 | 0.775 ± 0.001 | 60,052,565 |
| Noise multiplier 0.01 | 0.910 | 0.775 ± 0.005 | 605,257 |
| Noise multiplier 0.1 | 0.697 | 0.264 ± 0.027 | 6,526 |
| Noise multiplier 1 | 0.816 | 0.180 ± 0.000 | 113 |
| Noise multiplier 6 | 0.780 | 0.182 ± 0.004 | 10 |

Epsilon protects a hospital's whole contribution at δ = 10⁻⁵ and covers the weights only. Always predicting normal rhythm gives an accuracy of 0.816 and a macro F1 of 0.180, so the models at multipliers 1 and 6 have learned essentially nothing. **No setting gave both a useful model and a meaningful guarantee.** With only four hospitals, the noise is hardly averaged out.

## Threats to validity

- One dataset, one test fold, no external validation.
- Three seeds are enough to show instability but not for a statistical test.
- The comparison between the architectures reflects these two untuned models, not CNNs and Transformers in general.
- The centralised run keeps its optimiser state between epochs, and hospitals do not.
