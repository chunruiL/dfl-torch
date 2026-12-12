"""Resource allocation under unknown demand.

ResourceAllocation (one stage, closed-form task cost)
    decision layer:  min_z  sum_i p_i (d_hat_i - z_i)_+ + h_i (z_i - d_hat_i)_+
                     s.t.   sum_i z_i <= B,  z >= 0
    task cost:       sum_i p_i (d_i - z_i)_+ + h_i (z_i - d_i)_+        (true demand d)

AllocationWithTransfers (two stage, recourse layer)
    decision layer:  as above, plus a unit cost c per allocated unit
    recourse layer:  once d is known, move resource between entities through a hub at
                     cost t per unit moved, then pay p per unit short and h per unit left:
                     Q(z, d) = min_{s,r,u,o >= 0}  t * sum(r) + p.u + h.o
                               s.t. s <= z, sum(s) = sum(r),
                                    u >= d - (z - s + r),  o >= (z - s + r) - d
    task cost:       c * sum(z) + Q(z, d)

Demand enters only the right-hand sides of the constraints. Costs p, h and the budget B
are context parameters: they can come from the data (per instance) or from defaults.
"""

from __future__ import annotations

import cvxpy as cp
import torch

from .base import DecisionProblem, ProblemSpec, RecourseSpec, TwoStageProblem


def greedy_fill(d: torch.Tensor, priority: torch.Tensor, budget: torch.Tensor, allowed: torch.Tensor | None = None):
    """Exact allocation with known demand: fill entities in decreasing priority until B runs out."""
    if allowed is not None:
        d = d * allowed
    order = torch.argsort(priority, dim=-1, descending=True)
    d_sorted = torch.gather(d, -1, order)
    used_before = torch.cumsum(d_sorted, -1) - d_sorted
    z_sorted = torch.minimum(d_sorted, (budget.reshape(-1, 1) - used_before).clamp(min=0))
    return torch.empty_like(d).scatter_(-1, order, z_sorted)


def _allocation_problem(n: int, unit_cost: float = 0.0):
    demand = cp.Parameter(n, name="demand")
    budget = cp.Parameter(nonneg=True, name="budget")
    p = cp.Parameter(n, nonneg=True, name="shortage_cost")
    h = cp.Parameter(n, nonneg=True, name="overage_cost")
    z, u, o = cp.Variable(n, name="allocation"), cp.Variable(n), cp.Variable(n)
    objective = p @ u + h @ o + (unit_cost * cp.sum(z) if unit_cost else 0)
    constraints = [u >= demand - z, o >= z - demand, u >= 0, o >= 0, z >= 0, cp.sum(z) <= budget]
    return ProblemSpec(
        cp.Problem(cp.Minimize(objective), constraints),
        predicted=demand,
        decision=z,
        context={"budget": budget, "shortage_cost": p, "overage_cost": h},
    )


class ResourceAllocation(DecisionProblem):
    def __init__(self, n: int, shortage_cost=4.0, overage_cost=1.0, budget=None, smoothing: float = 0.05, **kwargs):
        self.n = n
        defaults = {"shortage_cost": shortage_cost, "overage_cost": overage_cost, "budget": budget}
        super().__init__(smoothing=smoothing, context_defaults=defaults, **kwargs)

    def build(self):
        return _allocation_problem(self.n)

    def postprocess(self, z):
        return z.clamp(min=0)

    def task_cost(self, z, y, ctx):
        p, h = ctx["shortage_cost"], ctx["overage_cost"]
        return (p * (y - z).clamp(min=0) + h * (z - y).clamp(min=0)).sum(-1)

    @torch.no_grad()
    def oracle_decision(self, y, ctx):
        return greedy_fill(y, ctx["shortage_cost"], ctx["budget"])


class AllocationWithTransfers(TwoStageProblem):
    def __init__(
        self,
        n: int,
        unit_cost: float = 1.0,
        transfer_cost: float = 0.5,
        shortage_cost=5.0,
        overage_cost=0.2,
        budget=None,
        smoothing: float = 0.05,
        **kwargs,
    ):
        self.n, self.unit_cost, self.transfer_cost = n, unit_cost, transfer_cost
        defaults = {"shortage_cost": shortage_cost, "overage_cost": overage_cost, "budget": budget}
        super().__init__(smoothing=smoothing, context_defaults=defaults, **kwargs)

    def build(self):
        return _allocation_problem(self.n, unit_cost=self.unit_cost)

    def build_recourse(self):
        n = self.n
        z = cp.Parameter(n, name="allocation")
        d = cp.Parameter(n, name="realized_demand")
        p = cp.Parameter(n, nonneg=True, name="shortage_cost")
        h = cp.Parameter(n, nonneg=True, name="overage_cost")
        s, r = cp.Variable(n, name="sent"), cp.Variable(n, name="received")
        u, o = cp.Variable(n, name="shortage"), cp.Variable(n, name="leftover")
        available = z - s + r
        problem = cp.Problem(
            cp.Minimize(self.transfer_cost * cp.sum(r) + p @ u + h @ o),
            [s >= 0, r >= 0, s <= z, cp.sum(s) == cp.sum(r), u >= d - available, o >= available - d, u >= 0, o >= 0],
        )
        return RecourseSpec(problem, decision=z, realized=d, context={"shortage_cost": p, "overage_cost": h})

    def postprocess(self, z):
        return z.clamp(min=0)

    def first_stage_cost(self, z, ctx):
        return self.unit_cost * z.sum(-1)

    @torch.no_grad()
    def oracle_decision(self, y, ctx):
        # Knowing demand, transfers are never needed: fill where a unit is worth its cost.
        p = ctx["shortage_cost"]
        return greedy_fill(y, p, ctx["budget"], allowed=(p > self.unit_cost).to(y.dtype))
