"""Differentiable resource-allocation layer built with cvxpylayers.

Downstream decision (one round, n entities, one shared resource):

    minimize_z   sum_i p_i * (d_i - z_i)_+  +  h_i * (z_i - d_i)_+  +  (gamma / 2) * ||z||^2
    subject to   sum_i z_i <= B,   z >= 0

    z_i : amount of resource given to entity i (the decision)
    d_i : demand of entity i (unknown at decision time -> replaced by the prediction d_hat_i)
    p_i : cost per unit of unmet demand (shortage / under-allocation)
    h_i : cost per unit of unused allocation (overage / waste)
    B   : resource budget available this round

The piecewise-linear terms are written with epigraph variables u >= (d_hat - z)_+ and
o >= (z - d_hat)_+, so that every parameter enters the problem affinely (DPP-compliant).
That lets p, h and B be cvxpy Parameters too, not just d_hat.

The small quadratic term (gamma / 2) ||z||^2 makes the solution unique and a Lipschitz
function of d_hat. Without it the problem is an LP, whose solution is piecewise constant
in d_hat (zero or undefined gradients) and is not unique when the budget binds.
"""

from __future__ import annotations

import cvxpy as cp
import torch
from cvxpylayers.torch import CvxpyLayer
from torch import nn


def build_allocation_problem(n: int, gamma: float):
    """Build the parametrized cvxpy problem. Returns (problem, parameters, variables)."""
    d_hat = cp.Parameter(n, name="d_hat")  # predicted demand, output of the network
    p = cp.Parameter(n, nonneg=True, name="shortage_cost")
    h = cp.Parameter(n, nonneg=True, name="overage_cost")
    B = cp.Parameter(nonneg=True, name="budget")

    z = cp.Variable(n, name="allocation")
    u = cp.Variable(n, name="shortage")  # u >= (d_hat - z)_+
    o = cp.Variable(n, name="overage")  # o >= (z - d_hat)_+

    objective = p @ u + h @ o + (gamma / 2) * cp.sum_squares(z)
    constraints = [
        u >= d_hat - z,
        o >= z - d_hat,
        u >= 0,
        o >= 0,
        z >= 0,
        cp.sum(z) <= B,
    ]
    problem = cp.Problem(cp.Minimize(objective), constraints)
    assert problem.is_dpp(), "problem must be DPP for cvxpylayers"
    return problem, [d_hat, p, h, B], [z]


class AllocationLayer(nn.Module):
    """Maps predicted demand d_hat (batch, n) to the optimal allocation z*(d_hat) (batch, n).

    p and h may be shape (n,) (shared across the batch) or (batch, n); B may be a scalar
    or shape (batch,). Gradients flow back to d_hat (and to p, h, B if they require grad).
    """

    # Default backend: Moreau (fast interior point). On rare, numerically awkward instances its
    # default step rule stops with "InsufficientProgress" and then refuses to backpropagate;
    # a slightly shorter maximum step avoided that in our tests.
    DEFAULT_SOLVER_ARGS = {"ipm_settings": {"max_step_fraction": 0.95}}

    def __init__(self, n: int, gamma: float = 0.05, solver: str | None = None, solver_args: dict | None = None):
        super().__init__()
        self.n = n
        self.gamma = gamma
        problem, params, variables = build_allocation_problem(n, gamma)
        self.problem = problem
        if solver is None and solver_args is None:
            solver_args = self.DEFAULT_SOLVER_ARGS
        self.layer = CvxpyLayer(problem, parameters=params, variables=variables, solver=solver, solver_args=solver_args)
        self._params, self._variables = params, variables
        self._fallback = None

    @property
    def fallback(self) -> CvxpyLayer:
        """Slower but very robust backend (diffcp + SCS), built on first use."""
        if self._fallback is None:
            self._fallback = CvxpyLayer(self.problem, parameters=self._params, variables=self._variables, solver="DIFFCP")
        return self._fallback

    def forward(
        self, d_hat: torch.Tensor, p: torch.Tensor, h: torch.Tensor, B: torch.Tensor, use_fallback: bool = False
    ) -> torch.Tensor:
        dtype = d_hat.dtype
        # The conic solvers work in float64; cast in and back out.
        args = [t.to(torch.float64) for t in (d_hat, p, h, torch.as_tensor(B, device=d_hat.device))]
        (z,) = (self.fallback if use_fallback else self.layer)(*args)
        # Remove tiny negative values left by solver tolerance.
        return z.clamp(min=0).to(dtype)


def realized_cost(z: torch.Tensor, d: torch.Tensor, p: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Cost of allocation z once the true demand d is revealed. Returns shape (batch,).

    This is the decision-focused training loss (without the gamma regularizer, which only
    smooths the decision rule and is not a real cost).
    """
    return (p * (d - z).clamp(min=0) + h * (z - d).clamp(min=0)).sum(-1)


@torch.no_grad()
def hindsight_allocation(d: torch.Tensor, p: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Exact optimal allocation if the demand d were known (no regularizer).

    With h >= 0 it never pays to allocate more than d_i, so the LP reduces to filling
    entities in decreasing order of shortage cost p_i until the budget runs out.
    """
    p = p.expand_as(d)
    B = torch.as_tensor(B, dtype=d.dtype, device=d.device).reshape(-1, 1).expand(d.shape[0], 1)
    order = torch.argsort(p, dim=-1, descending=True)
    d_sorted = torch.gather(d, -1, order)
    used_before = torch.cumsum(d_sorted, -1) - d_sorted
    z_sorted = torch.minimum(d_sorted, (B - used_before).clamp(min=0))
    return torch.empty_like(d).scatter_(-1, order, z_sorted)
