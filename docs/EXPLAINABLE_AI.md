# Explainable AI

Code: [`cardiofed/explain/`](../cardiofed/explain). Both methods explain **one class at a time**. The dashboard starts with the predicted rhythm, and you can select any other to see what supports it.

| | Grad-CAM | SHAP |
| --- | --- | --- |
| Question | *When* is the evidence? | *When, and in which lead?* |
| Output | 1000 values from 0 to 1 | 12 × 1000 signed values |
| Resolution | 80 ms (CNN), 100 ms (Transformer) | One sample, 10 ms |
| Evidence against a class | Not shown | Negative values |
| Passes through the model | One | 200 samples for each explanation |

## 1D Grad-CAM

The gradient of the class score with respect to the last feature maps is averaged over time to give one weight for each channel. The weighted sum of the maps, with negative values removed, is stretched to 1000 samples and divided by its maximum.

- All leads share one map, because the first convolution already mixes them.
- Both models average features over time before one linear layer. With such a head, Grad-CAM gives the same map as the original CAM method, up to scale.
- For the Transformer, the map covers encoder outputs. Self-attention has moved information between tokens by then, so a highlighted token may carry evidence from elsewhere in the ECG. Read these maps with more caution than the CNN's.

## SHAP

`shap.GradientExplainer` estimates SHAP values with expected gradients: it averages gradients along paths from background ECGs to the ECG in question. The background is 32 evenly spaced training ECGs from the same hospital, so an explanation does not need data from another hospital.

The values should add up to the class score minus the mean score of the background. Because they are sampled, a gap remains. It is returned as `residual` and shown in the dashboard as the additivity check. If it is large compared with the score, do not trust the details.

## Relevant time windows

`top_regions` lists up to five stretches where relevance exceeds half its peak, with the share of total relevance in each. For SHAP, the absolute values are first summed over leads and smoothed over 100 ms.

## What the tests check

A small model that responds only to lead II has a known correct explanation. Grad-CAM must highlight exactly the right window. SHAP must assign everything to lead II, nothing to the other leads, and add up to the score. Both methods are also run on both real architectures.

## Limitations

- An explanation describes the **model**, not the patient. A plausible map does not make a prediction correct.
- No cardiologist has reviewed the maps, and their faithfulness on real ECGs was not measured, for example by masking the highlighted regions.
- A rhythm is a pattern across the whole recording. Highlighting single moments shows it only in part.
- SHAP depends on the background, and gradients can be noisy for individual samples.

## References

- Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Lundberg and Lee (2017), *A Unified Approach to Interpreting Model Predictions*. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
