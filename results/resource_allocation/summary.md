# resource_allocation

Test set, mean ± std over 3 seed(s); 200 test instances. Perfect-information cost = 7.226. Regret = decision cost − perfect-information cost.

| predictor | decision cost ↓ | regret ↓ | normalized regret ↓ | prediction MSE |
|---|---:|---:|---:|---:|
| Two-stage (MSE) | 37.84 ± 0.61 | 30.62 ± 0.79 | 4.293 ± 0.56 | 4.029 ± 0.26 |
| Decision-focused | 34.48 ± 0.3 | 27.25 ± 0.46 | 3.821 ± 0.48 | 5.106 ± 0.44 |
| Hybrid (DFL + MSE) | 34.49 ± 0.3 | 27.27 ± 0.45 | 3.822 ± 0.48 | 4.992 ± 0.42 |
| [ref] MSE warm start only | 39.68 ± 1.4 | 32.45 ± 1.6 | 4.552 ± 0.63 | 4.034 ± 0.25 |
| [ref] plug-in true conditional mean | 38.23 ± 0.52 | 31 ± 0.53 | 4.345 ± 0.54 | 3.951 ± 0.22 |
| [ref] plug-in true conditional 0.8-quantile | 36 ± 0.6 | 28.77 ± 1.1 | 4.04 ± 0.57 | 6.804 ± 0.45 |

Training steps redone with the fallback solver: {'mse': 0, 'dfl': 4, 'hybrid': 8}
