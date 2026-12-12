Settings: `{'seeds': 3, 'T': 400, 'n_entities': 10, 'hidden': [4, 3], 'activation': 'tanh', 'gamma': 0.05, 'shortage_cost': 4.0, 'overage_cost': 1.0, 'budget': [0.9, 1.3], 'drift': 0.0, 'lr': 0.005, 'batch_rounds': 32, 'window': 200, 'steps_per_round': 1, 'mse_weight': 0.1, 'pretrain_rounds': 30, 'test_rounds': 500, 'methods': ['mse', 'dfl', 'hybrid'], 'out': 'results'}`

Held-out test rounds, mean ± std over 3 seeds. Hindsight-optimal cost (demand known) = 6.01.

| predictor | decision cost ↓ | regret ↓ | prediction MSE |
|---|---:|---:|---:|
| Two-stage (MSE) | 38.16 ± 0.97 | 32.15 ± 0.85 | 4.17 ± 0.13 |
| Decision-focused | 34.22 ± 0.86 | 28.21 ± 0.80 | 5.47 ± 0.03 |
| Hybrid (DFL + MSE) | 34.35 ± 0.75 | 28.34 ± 0.65 | 4.79 ± 0.21 |
| [ref] MSE warm start only | 38.17 ± 0.69 | 32.17 ± 0.72 | 4.33 ± 0.11 |
| [ref] plug-in true mean (best MSE) | 37.23 ± 0.73 | 31.22 ± 0.61 | 4.04 ± 0.11 |
| [ref] plug-in true critical quantile | 35.02 ± 0.67 | 29.01 ± 0.59 | 7.02 ± 0.18 |

Training steps retried with the fallback solver: {'mse': 0, 'dfl': 1, 'hybrid': 5}
