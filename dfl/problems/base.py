"""Decision problems: the part of the pipeline after the prediction layer.

    features x --prediction layer--> y_hat --decision layer--> z = z*(y_hat) --task cost--> cost(z, y)

A DecisionProblem bundles
  * the decision layer: a convex, DPP-compliant cvxpy problem in which the prediction
    y_hat is a cp.Parameter, re-solved (and differentiated) for every prediction;
  * context parameters: values known at decision time (a budget, costs, ...), taken from
    the data or from defaults;
  * the task cost: what the decision z actually costs once the true y is revealed. Either
    a closed-form torch expression (subclass DecisionProblem) or the optimal value of a
    recourse problem re-optimized with the true y (subclass TwoStageProblem);
  * the oracle: the best decision if y had been known in advance, used for regret.

Any problem cvxpylayers supports works: LP, QP, SOCP, SDP, exponential and power cones.
Integer variables and non-convex problems do not.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import cvxpy as cp
import torch

from ..layers import OptLayer


@dataclass
class ProblemSpec:
    """The decision (first-stage) problem."""

    problem: cp.Problem  # convex, DPP
    predicted: cp.Parameter  # receives the model's prediction y_hat
    decision: cp.Variable  # the decision z returned by the layer
    context: dict[str, cp.Parameter] = field(default_factory=dict)  # known at decision time


@dataclass
class RecourseSpec:
    """A second-stage problem, re-optimized after the true values are revealed.

    Must be feasible for every first-stage decision ("complete recourse")."""

    problem: cp.Problem  # Minimize(second-stage cost), convex, DPP
    decision: cp.Parameter  # the first-stage decision z, fixed
    realized: cp.Parameter  # the true value y of the predicted quantity
    context: dict[str, cp.Parameter] = field(default_factory=dict)


def _minimize_expr(problem: cp.Problem):
    obj = problem.objective
    return obj.expr if isinstance(obj, cp.Minimize) else -obj.expr


class DecisionProblem:
    """Subclass and implement `build()` and `task_cost()`.

    smoothing: adds (smoothing / 2) * ||z||^2 to the decision problem. Needed when the problem
        is an LP: an LP's solution is piecewise constant in its parameters, so its gradient is
        zero almost everywhere and not unique at the breakpoints.
    context_defaults: values for context parameters the data does not provide.
    """

    def __init__(
        self,
        smoothing: float = 0.0,
        context_defaults: dict | None = None,
        solver: str | None = None,
        solver_args: dict | None = None,
    ):
        spec = self.build()
        problem = spec.problem
        if smoothing:
            problem = cp.Problem(
                cp.Minimize(_minimize_expr(problem) + (smoothing / 2) * cp.sum_squares(spec.decision)),
                problem.constraints,
            )
        self.spec = ProblemSpec(problem, spec.predicted, spec.decision, dict(spec.context))
        self.smoothing = smoothing
        self.context_defaults = {k: v for k, v in (context_defaults or {}).items() if v is not None}
        self.decision_layer = OptLayer(
            problem, [spec.predicted, *spec.context.values()], [spec.decision], solver, solver_args
        )
        self._layers = [self.decision_layer]

    # ----- to implement -------------------------------------------------------------
    def build(self) -> ProblemSpec:
        raise NotImplementedError

    def task_cost(self, z: torch.Tensor, y: torch.Tensor, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        """Realized cost of decisions z (batch, ...) when the truth is y (batch, ...). Returns (batch,).
        Must be differentiable in z."""
        raise NotImplementedError

    # ----- optional hooks -------------------------------------------------------------
    def postprocess(self, z: torch.Tensor) -> torch.Tensor:
        """Clean up solver output, e.g. clip tiny negative values."""
        return z

    @torch.no_grad()
    def oracle_decision(self, y: torch.Tensor, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        """Best decision with perfect information. Default: the decision layer fed the true y.
        Override with an exact solution when the smoothing term would bias it."""
        return self.decide(y, ctx)

    # ----- framework ---------------------------------------------------------------------
    @property
    def target_shape(self) -> tuple[int, ...]:
        return tuple(self.spec.predicted.shape)

    def context_params(self) -> dict[str, cp.Parameter]:
        return dict(self.spec.context)

    def resolve_context(self, ctx: dict[str, torch.Tensor] | None, batch_size: int) -> dict[str, torch.Tensor]:
        """Context tensors batched as (batch, *param_shape), filled in from defaults where needed."""
        ctx = ctx or {}
        out = {}
        for name, param in self.context_params().items():
            shape = tuple(param.shape)
            if name in ctx:
                v = ctx[name].to(torch.float64)
            elif name in self.context_defaults:
                v = torch.as_tensor(self.context_defaults[name], dtype=torch.float64)
                v = torch.broadcast_to(v, shape).expand(batch_size, *shape)
            else:
                raise KeyError(
                    f"context value '{name}' is needed by the problem: provide it in the data "
                    f"(context column) or as a problem parameter"
                )
            if tuple(v.shape) != (batch_size, *shape):
                raise ValueError(f"context '{name}' has shape {tuple(v.shape)}, expected {(batch_size, *shape)}")
            out[name] = v
        return out

    def decide(self, y_hat: torch.Tensor, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        """Solve the decision problem for a batch of predictions (differentiable)."""
        (z,) = self.decision_layer(y_hat, *[ctx[name] for name in self.spec.context])
        return self.postprocess(z)

    @contextmanager
    def fallback(self):
        """Temporarily switch every optimization layer of this problem to the robust backend."""
        for layer in self._layers:
            layer.use_fallback = True
        try:
            yield
        finally:
            for layer in self._layers:
                layer.use_fallback = False


class TwoStageProblem(DecisionProblem):
    """Decision problem whose task cost comes from a recourse layer.

    task_cost(z, y) = first_stage_cost(z) + Q(z, y),
    Q(z, y) = optimal value of the recourse problem with z fixed and the true y plugged in.

    Q is computed with its own cvxpylayers layer (in epigraph form: minimize t subject to
    second-stage cost <= t), so its gradient with respect to z flows back into the decision
    layer and then into the prediction layer. Implement `build()`, `build_recourse()` and,
    if the first stage has a direct cost, `first_stage_cost()`.
    """

    def __init__(self, *, recourse_solver: str | None = None, recourse_solver_args: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        r = self.build_recourse()
        self.recourse_spec = r
        t = cp.Variable(name="recourse_cost")
        epigraph = cp.Problem(cp.Minimize(t), [_minimize_expr(r.problem) <= t, *r.problem.constraints])
        self.recourse_layer = OptLayer(
            epigraph, [r.decision, r.realized, *r.context.values()], [t], recourse_solver, recourse_solver_args
        )
        self._layers.append(self.recourse_layer)

    def build_recourse(self) -> RecourseSpec:
        raise NotImplementedError

    def first_stage_cost(self, z: torch.Tensor, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        return z.new_zeros(z.shape[0])

    def context_params(self) -> dict[str, cp.Parameter]:
        params = dict(self.spec.context)
        for name, p in getattr(self, "recourse_spec", RecourseSpec(None, None, None)).context.items():
            if name in params and tuple(params[name].shape) != tuple(p.shape):
                raise ValueError(f"context '{name}' has different shapes in the two stages")
            params.setdefault(name, p)
        return params

    def recourse_cost(self, z: torch.Tensor, y: torch.Tensor, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        (t,) = self.recourse_layer(z, y, *[ctx[name] for name in self.recourse_spec.context])
        return t.reshape(-1)

    def task_cost(self, z, y, ctx):
        return self.first_stage_cost(z, ctx) + self.recourse_cost(z, y, ctx)
