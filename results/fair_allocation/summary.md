# fair_allocation

Test set, mean ± std over 3 seed(s); 120 test instances. Perfect-information cost = -246.7. Regret = decision cost − perfect-information cost.

| predictor | decision cost ↓ | regret ↓ | normalized regret ↓ | prediction MSE |
|---|---:|---:|---:|---:|
| Two-stage (MSE) | -244 ± 1.5 | 2.675 ± 0.21 | 0.01084 ± 0.00085 | 5.748 ± 0.42 |
| Decision-focused | -244.2 ± 1.5 | 2.505 ± 0.18 | 0.01015 ± 0.00072 | 6.365 ± 0.51 |
| [ref] MSE warm start only | -241.6 ± 1.3 | 5.085 ± 0.77 | 0.0206 ± 0.0031 | 10.64 ± 1.8 |
| [ref] plug-in true conditional mean | -245 ± 1.5 | 1.723 ± 0.0094 | 0.006982 ± 4.7e-05 | 4.097 ± 0.11 |
