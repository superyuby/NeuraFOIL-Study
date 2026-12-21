# Test results for CNN and self-attention

Evaluated 200 cases on the chebyshev grid with symmetric geometry normalization. Both variants use mean pooling.

Cp and Cf MAEs are the co-primary metrics. Each station on each surface has equal weight. The suction peak error compares minimum Cp over ξ ≤ 0.10 separately on each surface, then averages absolute differences across surfaces and cases.

Each metric is averaged across seeds. Negative changes favor self-attention.

| Metric | CNN | Self-attention | Change |
|---|---:|---:|---:|
| Cp MAE | 0.01242019 | 0.00560006 | -54.91% |
| Cf MAE | 0.00003999 | 0.00002637 | -34.06% |
| Leading-edge suction peak MAE | 0.11219568 | 0.04432582 | -60.49% |
| Cl MAE | 0.00797699 | 0.00668081 | -16.25% |
| Cd MAE | 0.00006514 | 0.00005951 | -8.65% |
| 95th percentile of absolute Cd error | 0.00018306 | 0.00018596 | +1.58% |
| Cd MAE above 12.5° absolute incidence | 0.00025108 | 0.00022876 | -8.89% |

## Paired errors

Each difference is self-attention minus CNN. Each 95% interval resamples cases 5,000 times after averaging differences across seeds. It is conditional on these fits and excludes variation from retraining.

| Metric | Mean difference | 95% case bootstrap interval | Seeds with lower error |
|---|---:|---:|---:|
| Cp MAE | -0.00682013 | [-0.00815178, -0.00561698] | 3 of 3 |
| Cf MAE | -0.00001362 | [-0.00001627, -0.00001123] | 3 of 3 |
| Cd MAE | -0.00000564 | [-0.00001216, +0.00000133] | 3 of 3 |

| Seed | Δ Cp MAE | Δ Cf MAE | Δ Cd MAE |
|---:|---:|---:|---:|
| 42 | -0.00694325 | -0.00001363 | -0.00001195 |
| 43 | -0.00641479 | -0.00001327 | -0.00000341 |
| 44 | -0.00710234 | -0.00001397 | -0.00000155 |

[Per-model scores](test.csv) · [Per-case Cp differences](test_cp.csv) · [Per-case Cf differences](test_cf.csv) · [Per-case Cd differences](test_cd.csv)
