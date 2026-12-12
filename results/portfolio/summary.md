# portfolio

Test set, mean ± std over 3 seed(s); 200 test instances. Perfect-information cost = -0.04611. Regret = decision cost − perfect-information cost.

| predictor | decision cost ↓ | regret ↓ | normalized regret ↓ | prediction MSE |
|---|---:|---:|---:|---:|
| Two-stage (MSE) | -0.01543 ± 0.00072 | 0.03067 ± 0.00039 | 0.6654 ± 0.0085 | 0.001198 ± 0.0002 |
| Decision-focused | -0.01494 ± 0.00035 | 0.03117 ± 0.0011 | 0.6759 ± 0.01 | 0.002167 ± 0.00048 |
| Hybrid (DFL + MSE) | -0.01465 ± 0.00068 | 0.03145 ± 0.00035 | 0.6824 ± 0.0076 | 0.00162 ± 0.00016 |
| [ref] MSE warm start only | -0.01436 ± 0.0016 | 0.03175 ± 0.00063 | 0.6891 ± 0.027 | 0.001221 ± 0.00021 |
| [ref] plug-in true conditional mean | -0.01734 ± 0.0017 | 0.02877 ± 0.00085 | 0.6246 ± 0.029 | 0.001136 ± 0.00022 |

Training steps redone with the fallback solver: {'mse': 0, 'dfl': 11, 'hybrid': 67}
