# allocation_with_transfers

Test set, mean ± std over 3 seed(s); 200 test instances. Perfect-information cost = 101.8. Regret = decision cost − perfect-information cost.

| predictor | decision cost ↓ | regret ↓ | normalized regret ↓ | prediction MSE |
|---|---:|---:|---:|---:|
| Two-stage (MSE) | 115 ± 1.6 | 13.17 ± 0.6 | 0.1293 ± 0.005 | 4.029 ± 0.26 |
| Decision-focused | 113.1 ± 1.7 | 11.33 ± 0.59 | 0.1113 ± 0.0047 | 4.314 ± 0.33 |
| Hybrid (DFL + MSE) | 113.1 ± 1.7 | 11.33 ± 0.6 | 0.1113 ± 0.0048 | 4.317 ± 0.32 |
| [ref] MSE warm start only | 117.3 ± 2.4 | 15.52 ± 1.3 | 0.1523 ± 0.011 | 4.034 ± 0.25 |
| [ref] plug-in true conditional mean | 116.3 ± 1.1 | 14.56 ± 0.17 | 0.143 ± 0.0024 | 3.951 ± 0.22 |

Training steps redone with the fallback solver: {'mse': 0, 'dfl': 1, 'hybrid': 0}
