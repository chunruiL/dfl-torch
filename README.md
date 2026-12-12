# Decision-focused learning with cvxpylayers

Give it **data**, a **decision problem** and a **prediction model**. It trains the model
two ways, for prediction accuracy (MSE) and for decision quality (decision-focused
learning, DFL), and compares the decisions each produces.

One training step looks like this. The **prediction layer** turns features `x` into a
prediction. The **decision layer** solves a convex problem with that prediction as a
parameter. Once the true value is revealed, the **evaluation layer** scores the decision.
The gradient of the loss then flows back through both layers to the network weights. What
changes is *where* the prediction enters the problem:

**Predicting a cost (objective).** The feasible region is fixed. The predicted cost `ĉ` sets
the direction of improvement, and the optimum `z*` moves to another corner. With the true
`c`, `z*` is still feasible; the loss is how far it falls short of the best corner under `c`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-cost-dark.svg">
    <img src="docs/pipeline-cost-light.svg" width="100%"
         alt="Predicting a cost: features pass through the prediction layer to a predicted cost c-hat; in the decision layer the feasible region stays fixed while the cost direction turns and the optimum moves to another corner; once the true cost c is revealed, the evaluation layer measures the gap between the decision and the best corner under c, and the gradient flows back to the network weights.">
  </picture>
</p>

**Predicting a right-hand side (constraint).** The predicted `b̂` moves a constraint, so the
feasible region and the optimum `z*` move. With the true `b`, `z*` can be infeasible; the
evaluation layer corrects it (recourse) and the loss includes the cost of that correction.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-rhs-dark.svg">
    <img src="docs/pipeline-rhs-light.svg" width="100%"
         alt="Predicting a right-hand side: features pass through the prediction layer to a predicted right-hand side b-hat, which moves a constraint in the decision layer so the feasible region and the optimum move; once the true b is revealed, the decision is infeasible and the evaluation layer corrects it before computing the loss, and the gradient flows back to the network weights.">
  </picture>
</p>

**MSE vs DFL.** MSE training scores the prediction itself, so its gradient never passes
through the decision layer. DFL scores the decision.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/mse-vs-dfl-dark.svg">
    <img src="docs/mse-vs-dfl-light.svg" width="80%"
         alt="MSE training compares the prediction with the truth, so its gradient never passes through the decision layer; decision-focused training scores the decision, so its gradient flows back through the decision and evaluation layers.">
  </picture>
</p>

* **MSE (two-stage):** fit ŷ to y with squared loss, then optimize with ŷ.
* **DFL:** minimize the cost of the decisions directly. The gradient flows from the cost,
  through the optimization layers (implicit differentiation by
  [cvxpylayers](https://github.com/cvxpy/cvxpylayers)), into the prediction model.
* **Hybrid:** DFL plus a small MSE term.

The decision problem can be **any convex problem cvxpylayers can differentiate**: linear,
quadratic, second-order cone, exponential cone, power cone and semidefinite programs. It can
also be **two-stage**, with a recourse layer that re-optimizes once the truth is known.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                              # 14 tests, ~5 s
python -m dfl configs/resource_allocation.yaml         # ~1 min; writes results/resource_allocation/
python -m dfl configs/portfolio.yaml --set seeds=[0] --set training.epochs=10   # override any setting
```

Each run writes `summary.md` (comparison table), `results.json` (all metrics and training
curves) and `curves.png` (validation regret per epoch, or running regret online).

## Concepts

| piece | what it is | where |
|---|---|---|
| prediction layer | any `torch.nn.Module` mapping features to ŷ; built in: `mlp`, `linear` | `dfl/models.py` |
| decision layer | convex cvxpy problem; ŷ is a `cp.Parameter`; re-solved and differentiated for every prediction | `DecisionProblem.build()` |
| context | problem parameters known at decision time (budget, costs...), from the data or defaults | `ProblemSpec.context` |
| task cost | cost of decision z once the true y is known; closed form... | `DecisionProblem.task_cost()` |
| recourse layer | ...or the optimal value of a second-stage problem re-optimized with z fixed and the true y in it | `TwoStageProblem.build_recourse()` |
| oracle | best decision had y been known; **regret** = cost − oracle cost | `oracle_decision()` |

## Built-in problems

| name | type | uncertain quantity enters | task cost |
|---|---|---|---|
| `resource_allocation` | LP + smoothing (QP) | constraint right-hand sides (demand) | shortage `p` and waste `h` per unit |
| `allocation_with_transfers` | two-stage, LP recourse | first-stage RHS; recourse RHS | unit cost + **re-optimized** transfers between entities, then shortage/leftover |
| `portfolio` | QP | objective (expected returns) | negative mean–variance utility |
| `examples.fair_allocation:FairAllocation` | exponential cone | objective weights | negative weighted log utility |

Simulators: `heteroskedastic_demand` (per-entity features `(x1, x2)`, demand noise that
depends on the features) and `portfolio_returns` (returns depending nonlinearly on market
features). Both also provide *reference* predictions, such as the true conditional mean,
which are evaluated alongside the trained models.

## Your own data

**CSV, long layout**: one row per instance and entity (rounds × entities). Each entity gets
the same shared model, as in the 2 → 4 → 3 → 1 network:

```
instance,entity,x1,x2,demand,budget
0,0,-1.77,-1.75,4.26,101.8
0,1,-1.51,-1.79,2.50,101.8
...
```

```yaml
data:
  source: csv
  path: my_data.csv
  layout: long
  instance_col: instance
  entity_col: entity
  feature_cols: [x1, x2]
  target_col: demand                 # the uncertain quantity, revealed after the decision
  context_cols: {budget: budget}     # problem context name: column (constant per instance -> one value)
  split: {train: 0.6, val: 0.2, test: 0.2}
  shuffle: true                      # false keeps time order
```

**CSV, wide layout**: one row per instance, `feature_cols` and `target_cols` (one column
per entry of y). The model then maps all features to the whole vector ŷ.

**`.npz`**: arrays `X`, `Y`, optional `context_<name>`, `reference_<name>`.

**Python**: `DFLDataset(X, Y, context={...})` with tensors or arrays.

See `configs/csv_example.yaml` and `examples/make_example_csv.py`.

## Your own decision problem

Subclass `DecisionProblem`: build the cvxpy problem with the prediction as a parameter, and
say what a decision costs once the truth is known. The whole of `examples/fair_allocation.py`:

```python
class FairAllocation(DecisionProblem):
    def __init__(self, n, budget=None, floor=1e-2, **kwargs):
        self.n, self.floor = n, floor
        super().__init__(context_defaults={"budget": budget}, **kwargs)

    def build(self):
        weight = cp.Parameter(self.n, nonneg=True)      # receives the prediction
        budget = cp.Parameter(nonneg=True)              # known context
        z = cp.Variable(self.n)
        problem = cp.Problem(cp.Maximize(weight @ cp.log(z)), [cp.sum(z) <= budget, z >= self.floor])
        return ProblemSpec(problem, predicted=weight, decision=z, context={"budget": budget})

    def task_cost(self, z, y, ctx):                     # torch, differentiable in z
        return -(y * torch.log(z)).sum(-1)
```

Then reference it from a config: `problem: {name: "my_module:FairAllocation", params: {...}}`.

**Two-stage problems.** Subclass `TwoStageProblem` and also implement `build_recourse()`,
returning a `RecourseSpec`: a second-stage problem with the first-stage decision and the
true value as parameters. It must be feasible for every first-stage decision. Task cost =
`first_stage_cost(z)` + optimal recourse cost, and DFL backpropagates through both layers.
See `AllocationWithTransfers` in `dfl/problems/resource_allocation.py`.

**Rules from cvxpylayers.**
* The problem must be DPP: parameters enter affinely, and a parameter may multiply only a
  parameter-free expression. The framework checks this and explains if not.
* Linear programs need `smoothing > 0`, which adds `(smoothing/2)‖z‖²`. Without it, small
  changes in ŷ don't change the decision, so the gradient is zero almost everywhere.
* Integer and non-convex problems are not supported.

**Your own model:** `model: {name: "my_module:MyNet", params: {...}}`, constructed as
`MyNet(x_shape=..., y_shape=..., **params)`. **Your own loss:** decorate
`fn(model, problem, batch, cfg)` with `@register_loss("name")`, or list it as `"my_module:fn"`.

## Config reference

```yaml
name: my_experiment
seeds: [0, 1, 2]          # repeats: data split / simulation, model init, batching
output: results/my_experiment
save_models: false        # true: also save each trained model's weights

data: {...}               # see "Your own data"; or source: simulator, simulator: <name>, params: {...}

problem:
  name: resource_allocation          # registered name or "module:Class"
  params: {shortage_cost: 4.0, overage_cost: 1.0, smoothing: 0.05}
  # "data:<key>" takes a value from the dataset's meta (e.g. covariance: "data:covariance");
  # n (problem size) is inferred from the data when omitted

model:
  name: mlp                          # mlp | linear | "module:Class"
  params: {hidden: [4, 3], activation: tanh, nonneg_output: true}

training:
  mode: offline                      # offline | online
  methods: [mse, dfl, hybrid]
  warm_start_epochs: 50              # shared MSE warm start before the methods diverge
  epochs: 30                         # offline
  batch_size: 32
  lr: 0.005
  mse_weight: 0.1                    # hybrid
  select_by: val_regret              # offline model selection: val_regret | val_loss | last
  history: 0.05                      # online: first fraction = warm-start history
  test: 0.2                          # online: last fraction = held-out test
  window: 200                        # online: sliding window of past instances for updates
  steps_per_round: 1                 # online
  overrides: {dfl: {lr: 0.001}}      # per-method settings
```

## Example results

Test-set **regret** (decision cost minus perfect-information cost; lower is better), mean
± std over 3 seeds, with each config's default settings. Full tables, including decision
cost, prediction MSE and reference predictors, are in `results/<name>/summary.md`.

| config | problem | MSE | DFL | hybrid | DFL vs MSE |
|---|---|---:|---:|---:|---:|
| `resource_allocation` | QP (smoothed LP), offline | 30.62 ± 0.79 | **27.25 ± 0.46** | 27.27 ± 0.45 | −11% |
| `resource_allocation_online` | same, online | 32.64 ± 0.72 | **28.63 ± 0.70** | 28.62 ± 0.67 | −12% |
| `allocation_with_transfers` | two-stage, LP recourse | 13.17 ± 0.60 | **11.33 ± 0.59** | 11.33 ± 0.60 | −14% |
| `csv_example` | CSV input, resource allocation | 40.56 ± 2.8 | **36.38 ± 2.6** | – | −10% |
| `custom_problem` | exponential cone | 2.675 ± 0.21 | **2.505 ± 0.18** | – | −6% |
| `portfolio` | QP, returns in objective | **0.0307 ± 0.0004** | 0.0312 ± 0.0011 | 0.0315 ± 0.0004 | +2% |

In every allocation example, DFL makes **less accurate** predictions (higher MSE) but
**better decisions**. Shortages cost more than waste, and demand is noisier for some entities
than others, so the conditional mean (what MSE learns) is the wrong thing to plan with.

The portfolio case is the counterexample. The uncertain returns enter a *linear* objective,
so the conditional mean is already the right input. A linear model gets close to it, and DFL's
noisier gradient does not pay off. Whether DFL helps depends on the problem, and this
framework is there to find out.

![validation regret, resource allocation](results/resource_allocation/curves.png)

## Notes

* **Solver.** cvxpylayers ≥ 1.0 uses the Moreau interior-point solver by default. On rare
  instances it can't differentiate a problem; that training step is then redone with the
  `DIFFCP` (SCS) backend, and the summary reports how often this happened. Pass `solver` /
  `solver_args` as problem params to choose another backend.
* **Zero gradients can be correct.** For example, when a budget binds and all entities
  have the same shortage cost, moving resource between entities doesn't change the cost.
* **Scale.** Every DFL step solves (and differentiates) one problem per instance in the
  batch. Problems with a few hundred variables train in seconds to minutes on a CPU.

## Layout

```
dfl/
  problems/   base.py (DecisionProblem, TwoStageProblem), resource_allocation.py, portfolio.py
  layers.py   cvxpylayers wrapper (DPP check, float64, fallback backend)
  data.py     DFLDataset, CSV / npz loaders, splits
  simulators.py, models.py, losses.py, train.py, evaluate.py, experiment.py, __main__.py
configs/      one YAML per example
examples/     fair_allocation.py (custom problem), make_example_csv.py, data/demand.csv
docs/         README figures (cost and RHS training steps, MSE vs DFL); python docs/make_figures.py [--gif]
tests/
```
