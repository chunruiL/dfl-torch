# dfl-torch

Decision-focused learning (DFL) in PyTorch, built on differentiable convex optimization
([cvxpylayers](https://github.com/cvxpy/cvxpylayers)). It trains a predictor for the quality
of the decisions it leads to, not only for prediction accuracy, and compares the two.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-rhs-dark.svg">
    <img src="docs/pipeline-rhs-light.svg" width="100%"
         alt="One training step: features pass through the prediction layer to a predicted right-hand side b-hat, which moves a constraint in the decision layer so the feasible region and the optimum move; once the true b is revealed, the evaluation layer corrects the infeasible decision and computes the loss, and the gradient flows back through both layers to the network weights.">
  </picture>
</p>

The **prediction layer** estimates an uncertain right-hand side `b̂`, such as demand. The
**decision layer** solves a convex problem with `b̂` as a parameter. Once the true `b` is
known, the **evaluation layer** corrects the decision if it is infeasible and scores it.
The gradient of that score flows back through both layers into the network.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/mse-vs-dfl-dark.svg">
    <img src="docs/mse-vs-dfl-light.svg" width="80%"
         alt="MSE training compares the prediction with the truth, so its gradient never passes through the decision layer; decision-focused training scores the decision, so its gradient flows back through the decision and evaluation layers.">
  </picture>
</p>

## Quick start

```bash
pip install -r requirements.txt
python -m dfl configs/resource_allocation.yaml
```

This trains the same model three ways (MSE, DFL, and a hybrid of the two) and writes a
comparison table and training curves to `results/`.

## Example: resource allocation

Ten entities share a budget $B$. Entity $i$ has an unknown demand $d_i$, which a small network
(2 → 4 → 3 → 1) predicts from its features $x_i$. Allocations $z$ are chosen before demand
is known:

```math
\min_{z \ge 0} \; \sum_i p\,(d_i - z_i)_+ \;+\; h\,(z_i - d_i)_+ \qquad \text{s.t.} \;\; \sum_i z_i \le B
```

A unit of shortage costs $p = 4$ and a unit of waste $h = 1$, and demand is noisier for
some entities than for others. The data is simulated.

<p align="center">
  <img src="results/resource_allocation/curves.png" width="75%"
       alt="Validation regret per training epoch: decision-focused and hybrid training settle around 27, two-stage MSE training around 31.">
</p>

| training | decision cost ↓ | prediction error (MSE) |
|---|---:|---:|
| MSE | 37.8 | **4.0** |
| DFL | **34.5** | 5.1 |
| Hybrid | **34.5** | 5.0 |

<sub>Test set, mean of 3 seeds. Knowing demand in advance would cost 7.2.</sub>

DFL predicts demand *less* accurately but makes decisions about 9% cheaper. Because shortages
cost more than waste, it learns to aim above average demand where demand is volatile, which
MSE training never does.

## Other examples

| config | what it shows | regret, MSE → DFL |
|---|---|---:|
| `allocation_with_transfers` | two-stage problem: transfers re-optimized once demand is known | 13.2 → **11.3** |
| `resource_allocation_online` | the example above, learning round by round | 32.6 → **28.6** |
| `csv_example` | the example above, read from a CSV file | 40.6 → **36.4** |
| `custom_problem` | a user-defined problem (log utility, exponential cone) | 2.68 → **2.51** |
| `portfolio` | uncertain returns in a quadratic objective: DFL does not help | **0.0307** → 0.0312 |

## Your own problem and data

- **Problem:** any convex problem cvxpylayers can differentiate (LP, QP, SOCP, exponential
  cone, …). Write it in cvxpy with the prediction as a `cp.Parameter`, and say what a decision
  costs once the truth is known. See [`examples/fair_allocation.py`](examples/fair_allocation.py).
- **Data:** a CSV with one row per instance and entity. See
  [`configs/csv_example.yaml`](configs/csv_example.yaml).
