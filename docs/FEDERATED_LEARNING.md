# Federated learning

Code: [`cardiofed/federated/`](../cardiofed/federated).

## One round

1. The server sends the global weights *w* and the round number to all four hospitals. FedProx adds `proximal-mu`.
2. Each hospital loads the weights, trains for `local_epochs` on its own ECGs, and returns its weights, its number of ECGs, its mean loss and the size of its update.
3. If clipping is on, the hospital shortens its update, and adds noise if configured, before anything is sent.
4. The server averages the weights.
5. The server sends the new global weights out again. Each hospital scores them on its validation ECGs and returns a 5 × 5 confusion matrix and its loss at 101 temperatures.
6. The server adds the confusion matrices and computes the exact global macro F1. It keeps the weights of the best round.

After the last round, the best weights are calibrated and scored on the held-out test ECGs.

All four hospitals take part in every round. Partial participation is not implemented.

## FedAvg

With *n<sub>k</sub>* training ECGs in hospital *k*, the server computes

$$w_{t+1} = \sum_k \frac{n_k}{\sum_j n_j}\, w_{t+1}^{(k)}$$

This is Flower's `FedAvg` strategy. A test recomputes the average from the intercepted replies and compares it with the global model. On the recording-site partition, Alpha has 45.7% of the weight and Delta only 5.5%.

## FedProx

The server averages in the same way. The difference is in the hospital, which minimises

$$F_k(w) + \frac{\mu}{2}\lVert w - w_t \rVert^2$$

The added term penalises distance from the global weights *w<sub>t</sub>* and so limits how far hospitals drift apart when their data differ. Flower's `FedProx` strategy sends µ, and `train_round` adds the term to the loss. Note that the norm is **squared**, as in the paper. The example in Flower's own docstring leaves the square out. A test checks that a large µ keeps updates smaller than FedAvg does.

## Partitions

| Name | Rule | What it represents |
| --- | --- | --- |
| `site` | PTB-XL's recording site. The three largest sites are Alpha, Beta and Gamma. All other sites form Delta. | Real differences between institutions |
| `dirichlet` | Each rhythm is split across hospitals by a Dirichlet(0.5) draw | Strong label skew |
| `iid` | Patients are dealt out evenly at random | A best case without skew |

Patients are assigned, not ECGs, so one patient's recordings never sit in two hospitals. If a patient was recorded at several sites, the most frequent one counts.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `rounds` | 30 | Communication rounds |
| `local_epochs` | 1 | Passes over local data in each round |
| `batch_size` | 64 | |
| `learning_rate` | 0.001 | Cosine decay to 5% over the rounds |
| `weight_decay` | 0.01 | AdamW |
| `proximal_mu` | 0.01 | FedProx only |
| `clip_norm`, `noise_multiplier` | 0, 0 | See [PRIVACY_AND_SECURITY.md](PRIVACY_AND_SECURITY.md) |

```powershell
.venv\Scripts\python -m cardiofed train --strategy fedprox --proximal-mu 0.1 --rounds 30
```

## Communication

The CNN has 607,941 parameters, about 2.4 MB as 32-bit floats. Thirty rounds with four hospitals send 292 MB from the hospitals to the server. The server sends twice as much, because it distributes weights for training and again for validation. Nothing is compressed.

## Differences from a real deployment

Hospitals share a process, a clock and a GPU. There is no network, no encryption, no authentication and no hospital that drops out. The final test pools predictions from all hospitals so that ROC-AUC and confidence intervals can be computed. A real deployment could not do that as easily.

## References

- McMahan et al. (2017), *Communication-Efficient Learning of Deep Networks from Decentralized Data*. [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
- Li et al. (2020), *Federated Optimization in Heterogeneous Networks*. [arXiv:1812.06127](https://arxiv.org/abs/1812.06127)
- Hsieh et al. (2020), *The Non-IID Data Quagmire of Decentralized Machine Learning*. [arXiv:1910.00189](https://arxiv.org/abs/1910.00189)
- Beutel et al. (2020), *Flower: A Friendly Federated Learning Research Framework*. [arXiv:2007.14390](https://arxiv.org/abs/2007.14390)
