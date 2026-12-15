# Models

Both models take a batch of shape `(batch, 12, 1000)` and return five logits in the order `NSR, AF, TACHY, BRADY, SARRH`. Both split their forward pass into `features(x)`, which returns `(batch, channels, time)`, and `classify(features)`, which averages over time and applies a linear layer. Grad-CAM uses that split.

| | 1D CNN | Transformer |
| --- | --- | --- |
| Class | [`ECGConvNet`](../cardiofed/models/cnn.py) | [`ECGTransformer`](../cardiofed/models/transformer.py) |
| Parameters | 607,941 | 409,445 |
| Feature shape | 128 channels × 125 steps of 80 ms | 96 channels × 100 steps of 100 ms |
| Normalisation | GroupNorm, 8 groups | LayerNorm |
| Dropout | 0.2 | 0.1 |

## 1D CNN

| Stage | Output | Detail |
| --- | --- | --- |
| Input | 12 × 1000 | Leads are channels |
| Stem | 32 × 500 | Convolution, kernel 15, stride 2 |
| Residual block 1 | 32 × 500 | Two convolutions, kernel 9 |
| Residual block 2 | 64 × 250 | Stride 2 |
| Residual block 3 | 128 × 125 | Stride 2 |
| Residual block 4 | 128 × 125 | |
| Head | 5 | Mean over time, dropout, linear |

Each residual block is convolution, GroupNorm, GELU, dropout, convolution and GroupNorm, plus a skip connection and a final GELU.

## Transformer

| Stage | Output | Detail |
| --- | --- | --- |
| Input | 12 × 1000 | |
| Signal embedding | 100 × 96 | Convolution with kernel 15, GELU, then a convolution with kernel 10 and stride 10. Each token covers 100 ms. |
| Positional encoding | 100 × 96 | Fixed sine and cosine values added to the tokens |
| Encoder | 100 × 96 | Four pre-norm blocks, each with 4-head self-attention and a feed-forward layer of width 192 |
| Head | 5 | LayerNorm, mean over tokens, dropout, linear |

Self-attention compares every token with every other one. In principle that suits rhythm, which depends on the spacing of distant beats.

## Training

- AdamW, learning rate 0.001 with cosine decay to 5%, weight decay 0.01, batch size 64, gradients clipped to norm 1.
- Cross-entropy with square-root inverse-frequency class weights.
- The round with the best validation macro F1 is kept. The test set plays no part in that choice.
- Neither architecture nor any hyperparameter was tuned. Each was chosen once. The scores are a baseline, not the best these models can do.

## Calibration

The logits are divided by one temperature, fitted on the validation data (Guo et al., 2017). Each hospital reports its summed loss at 101 fixed temperatures between 0.25 and 8. The server adds the lists and takes the minimum, which is exactly the result of the same search on pooled data. A test checks that equality. Dividing by a temperature never changes the predicted class.

## Saved models

`artifacts/runs/<run id>/model.pt` holds the weights, temperature, settings and data source. It is loaded with `weights_only=True`, so opening it cannot execute code. Model files are not committed.

Reference: Guo et al. (2017), *On Calibration of Modern Neural Networks*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
