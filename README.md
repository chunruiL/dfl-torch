# Decision-focused learning for online resource allocation (cvxpylayers)

A neural network predicts each entity's unknown **demand**; a convex optimization layer
turns the predictions into an **allocation** of a limited resource; the network is trained
on the **cost of that allocation** once the real demand is revealed, by differentiating
through the optimizer with [cvxpylayers](https://github.com/cvxpy/cvxpylayers).

```
x_i = (x1, x2) ──MLP f_θ──▶ d̂_i ──CvxpyLayer──▶ z*(d̂) ──▶ cost(z*, d) ──▶ ∂cost/∂θ
   features         (W0,b0)σ (W1,b1)σ (W2,b2)       allocation     true demand revealed
```

## Model

**Predictor** (`dfl/model.py`): the network in the sketch, 2 inputs → 4 → 3 → 1 with
activation σ (tanh by default), one network shared by all entities, softplus on the
output so predicted demand is non-negative. Widths and activation are arguments.

**Decision layer** (`dfl/allocation.py`): for one round with n entities and budget B,

$$
z^*(\hat d) = \arg\min_{z \ge 0,\ \sum_i z_i \le B}\ \sum_i p_i\,(\hat d_i - z_i)_+ + h_i\,(z_i - \hat d_i)_+ + \tfrac{\gamma}{2}\lVert z\rVert^2
$$

* `p_i` cost per unit of unmet demand, `h_i` cost per unit of wasted allocation.
* The `( · )_+` terms are written with epigraph variables, so every parameter enters
  affinely: the problem is DPP and `d̂`, `p`, `h`, `B` are all `cp.Parameter`s.
* The small `γ/2‖z‖²` term makes `z*` unique and Lipschitz in `d̂`. Without it the problem
  is an LP: `z*` is piecewise constant in `d̂` (zero gradients) and not unique when the
  budget binds.

**Training signals** (`dfl/online.py`):

| method | loss on a minibatch of past rounds |
|---|---|
| `mse` (two-stage) | `‖f_θ(x) − d‖²` |
| `dfl` | `Σ_i p_i (d_i − z*_i)_+ + h_i (z*_i − d_i)_+` with `z* = z*(f_θ(x))` |
| `hybrid` | `dfl + 0.1 · mse` |

**Online protocol**: each round, observe `x_t` and `B_t` → predict → allocate → demand
`d_t` revealed → pay the cost, log regret against the hindsight-optimal allocation →
take a gradient step on a minibatch from a sliding window (newest round always included).
All methods start from the same MSE warm start on a short history.

## Synthetic environment (`dfl/data.py`)

`d = max(0, μ(x) + s(x)·ε)` with `μ(x) = 10 + 4 sin(1.5 x1) + 2 x2` and volatility
`s(x) = 0.5 + 2.5 σ(3 x2)`. Shortage costs 4× overage (`p = 4, h = 1`), and the budget
is `U(0.9, 1.3) × Σ μ`, so it binds in some rounds and not in others.

Squared loss learns `E[d | x]`, the minimizer of the expected squared loss (unique up to a set of
`x` of probability zero). But with `p ≠ h` the cost-optimal amount to plan for is closer to the
`p/(p+h)` quantile, and because the noise depends on `x`, that quantile is not just a shifted mean.
The budget couples the entities, so even the true quantile is not the best input to the optimizer.

## Results (default settings, 3 seeds, `python run_experiment.py`)

Held-out test rounds. Hindsight-optimal cost (demand known in advance) = 6.01.

| predictor | decision cost ↓ | regret ↓ | prediction MSE |
|---|---:|---:|---:|
| Two-stage (MSE) | 38.16 ± 0.97 | 32.15 ± 0.85 | 4.17 ± 0.13 |
| **Decision-focused** | **34.22 ± 0.86** | **28.21 ± 0.80** | 5.47 ± 0.03 |
| Hybrid (DFL + MSE) | 34.35 ± 0.75 | 28.34 ± 0.65 | 4.79 ± 0.21 |
| [ref] plug-in true mean `E[d\|x]` | 37.23 ± 0.73 | 31.22 ± 0.61 | 4.04 ± 0.11 |
| [ref] plug-in true critical quantile | 35.02 ± 0.67 | 29.01 ± 0.59 | 7.02 ± 0.18 |

Decision-focused training cuts the decision cost by about 10% even though its demand
predictions are *less* accurate in squared error. With this small (4, 3) network it also
beats plugging in the true conditional mean, and even the true per-entity quantile,
because it learns predictions that work well *through the budget constraint*.

![online regret](results/online_regret.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests            # layer vs cvxpy, gradient vs finite differences, oracle vs LP
python run_experiment.py             # ~1 minute on 4 CPU cores
python run_experiment.py --hidden 32 32 --drift 0.01 --seeds 5   # see --help for all options
```

## Notes

* **Zero gradients are sometimes correct.** If the budget binds and every entity has the
  same shortage cost, moving resource between entities does not change the cost, so the
  gradient is exactly zero; those rounds carry no decision signal.
* **Solver.** cvxpylayers ≥ 1.0 uses the Moreau interior-point solver by default
  (a batch of 32 problems solves and differentiates in a few ms). On rare instances it
  stops with `InsufficientProgress` and refuses to backpropagate; the training loop then
  redoes that step with the `DIFFCP` (SCS) backend and counts it (`solver_fallbacks`).
* **Extending the decision problem.** Edit `build_allocation_problem`; anything DPP works.
  Examples: per-entity caps or minimum service levels, several resource types
  (`z` of shape n × m with one budget per type), entity-specific `p_i`, `h_i`
  (then give the network those as extra input features).
