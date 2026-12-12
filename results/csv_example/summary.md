# csv_example

Test set, mean ± std over 3 seed(s); 100 test instances. Perfect-information cost = 8.606. Regret = decision cost − perfect-information cost.

| predictor | decision cost ↓ | regret ↓ | normalized regret ↓ | prediction MSE |
|---|---:|---:|---:|---:|
| Two-stage (MSE) | 49.16 ± 3.3 | 40.56 ± 2.8 | 4.742 ± 0.4 | 5.746 ± 0.48 |
| Decision-focused | 44.99 ± 3.2 | 36.38 ± 2.6 | 4.249 ± 0.32 | 6.541 ± 0.42 |
| [ref] MSE warm start only | 70.46 ± 7 | 61.85 ± 6.5 | 7.213 ± 0.67 | 10.85 ± 2.1 |

Training steps redone with the fallback solver: {'mse': 0, 'dfl': 4}
