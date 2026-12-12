"""Thin wrapper around cvxpylayers' CvxpyLayer.

Adds three things the rest of the framework relies on:
  * a clear error when a problem is not DPP (cvxpylayers' requirement),
  * float64 inputs (conic solvers are run in double precision),
  * a robust fallback backend (diffcp + SCS) that the trainer switches to when the
    fast default backend cannot differentiate some problem in a batch.
"""

from __future__ import annotations

import cvxpy as cp
import torch
from cvxpylayers.torch import CvxpyLayer
from torch import nn


class OptLayer(nn.Module):
    # cvxpylayers >= 1.0 uses the Moreau interior-point solver by default. On rare,
    # numerically awkward instances its default step rule stops with "InsufficientProgress"
    # and it then refuses to backpropagate; a slightly shorter maximum step avoids most of these.
    DEFAULT_SOLVER_ARGS = {"ipm_settings": {"max_step_fraction": 0.95}}

    def __init__(
        self,
        problem: cp.Problem,
        parameters: list[cp.Parameter],
        variables: list[cp.Variable],
        solver: str | None = None,
        solver_args: dict | None = None,
    ):
        super().__init__()
        if not problem.is_dcp(dpp=True):
            raise ValueError(
                "The optimization problem is not DPP, so cvxpylayers cannot differentiate it. "
                "Parameters must enter affinely, and a parameter may only multiply a "
                "parameter-free expression. See https://www.cvxpy.org/tutorial/dpp/index.html"
            )
        if solver is None and solver_args is None:
            solver_args = self.DEFAULT_SOLVER_ARGS
        self.problem = problem
        self._cp_params = list(parameters)
        self._cp_vars = list(variables)
        self.layer = CvxpyLayer(problem, parameters=self._cp_params, variables=self._cp_vars, solver=solver, solver_args=solver_args)
        self._fallback: CvxpyLayer | None = None
        self.use_fallback = False

    @property
    def fallback(self) -> CvxpyLayer:
        if self._fallback is None:
            self._fallback = CvxpyLayer(self.problem, parameters=self._cp_params, variables=self._cp_vars, solver="DIFFCP")
        return self._fallback

    def forward(self, *params: torch.Tensor) -> tuple[torch.Tensor, ...]:
        args = [p.to(torch.float64) if torch.is_tensor(p) else torch.as_tensor(p, dtype=torch.float64) for p in params]
        return (self.fallback if self.use_fallback else self.layer)(*args)
