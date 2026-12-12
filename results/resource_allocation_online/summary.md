# resource_allocation_online

Test set, mean ± std over 3 seed(s); 360 test instances. Perfect-information cost = 7.109. Regret = decision cost − perfect-information cost.

| predictor | decision cost ↓ | regret ↓ | normalized regret ↓ | prediction MSE |
|---|---:|---:|---:|---:|
| Two-stage (MSE) | 39.75 ± 1.2 | 32.64 ± 0.72 | 4.629 ± 0.42 | 4.25 ± 0.073 |
| Decision-focused | 35.74 ± 0.98 | 28.63 ± 0.7 | 4.063 ± 0.41 | 5.321 ± 0.32 |
| Hybrid (DFL + MSE) | 35.73 ± 0.97 | 28.62 ± 0.67 | 4.062 ± 0.4 | 5.23 ± 0.28 |
| [ref] MSE warm start only | 41.21 ± 2.4 | 34.1 ± 1.9 | 4.821 ± 0.31 | 4.594 ± 0.2 |
| [ref] plug-in true conditional mean | 38.53 ± 1.1 | 31.42 ± 0.7 | 4.457 ± 0.42 | 4.141 ± 0.061 |
| [ref] plug-in true conditional 0.8-quantile | 36.72 ± 1.1 | 29.61 ± 0.47 | 4.198 ± 0.36 | 7.002 ± 0.13 |

Training steps redone with the fallback solver: {'mse': 0, 'dfl': 2, 'hybrid': 3}
