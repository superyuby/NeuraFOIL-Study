# Validation results for CNN and self-attention

Evaluated 80 cases on the chebyshev grid with symmetric geometry normalization. Both variants use mean pooling.

Cp and Cf MAEs are the co-primary metrics. Each station on each surface has equal weight. The suction peak error compares minimum Cp over ξ ≤ 0.10 separately on each surface, then averages absolute differences across surfaces and cases.

Each metric is averaged across seeds. Negative changes favor self-attention.

| Metric | CNN | Self-attention | Change |
|---|---:|---:|---:|
| Cp MAE | 0.01219557 | 0.00520402 | -57.33% |
| Cf MAE | 0.00003831 | 0.00002427 | -36.64% |
| Leading-edge suction peak MAE | 0.12144288 | 0.04226275 | -65.20% |
| Cl MAE | 0.00703417 | 0.00591467 | -15.92% |
| Cd MAE | 0.00008405 | 0.00006872 | -18.24% |
| 95th percentile of absolute Cd error | 0.00022379 | 0.00020162 | -9.91% |
| Cd MAE above 12.5° absolute incidence | 0.00037968 | 0.00036600 | -3.60% |

## Paired errors

Each difference is self-attention minus CNN. Each 95% interval resamples cases 5,000 times after averaging differences across seeds. It is conditional on these fits and excludes variation from retraining.

| Metric | Mean difference | 95% case bootstrap interval | Seeds with lower error |
|---|---:|---:|---:|
| Cp MAE | -0.00699155 | [-0.00945463, -0.00503287] | 3 of 3 |
| Cf MAE | -0.00001404 | [-0.00001874, -0.00001018] | 3 of 3 |
| Cd MAE | -0.00001533 | [-0.00004668, +0.00000497] | 3 of 3 |

| Seed | Δ Cp MAE | Δ Cf MAE | Δ Cd MAE |
|---:|---:|---:|---:|
| 42 | -0.00683837 | -0.00001406 | -0.00002632 |
| 43 | -0.00666714 | -0.00001315 | -0.00001727 |
| 44 | -0.00746913 | -0.00001490 | -0.00000239 |

Each checkpoint minimized validation loss, so these scores reflect model selection.

## Sensitivity to a leading-edge perturbation

A smooth bump on the upper surface peaks at 0.001 chord within ξ < 0.10. Flow and station coordinates stay fixed. Values are mean absolute prediction changes on both surfaces at ξ ≥ 0.70, in physical units. They measure sensitivity only.

| Seed | Variant | Mean absolute Cp change | Mean absolute Cf change |
|---:|---|---:|---:|
| 42 | cnn | 0 | 0 |
| 42 | self_attention | 0.000267953 | 1.72829e-06 |
| 43 | cnn | 0 | 0 |
| 43 | self_attention | 0.000186727 | 1.50188e-06 |
| 44 | cnn | 0 | 0 |
| 44 | self_attention | 0.000318407 | 2.14363e-06 |

[Per-model scores](val.csv) · [Per-case Cp differences](val_cp.csv) · [Per-case Cf differences](val_cf.csv) · [Per-case Cd differences](val_cd.csv)
