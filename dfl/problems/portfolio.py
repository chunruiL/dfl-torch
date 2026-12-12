"""Mean-variance portfolio: the uncertain quantity (asset returns) is in the objective.

    decision layer:  min_w  -r_hat . w + (lambda / 2) w' Sigma w    s.t. sum(w) = 1, (w >= 0)
    task cost:       -r . w + (lambda / 2) w' Sigma w                  (realized returns r)

A quadratic program, strictly convex when Sigma is positive definite, so no smoothing is
needed. Because the objective is linear in r, plugging in E[r | x] is decision-optimal
when the prediction model is well specified; decision-focused training helps when it is
not (for example a linear model of a nonlinear relationship).
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import torch

from .base import DecisionProblem, ProblemSpec


class MeanVariancePortfolio(DecisionProblem):
    def __init__(self, n: int, covariance, risk_aversion: float = 5.0, long_only: bool = True, smoothing: float = 0.0, **kwargs):
        self.n = n
        self.cov = np.asarray(covariance, dtype=float)
        self.risk_aversion = risk_aversion
        self.long_only = long_only
        self.chol = np.linalg.cholesky(self.cov)  # Sigma = L L'
        self._chol_t = torch.as_tensor(self.chol, dtype=torch.float64)
        super().__init__(smoothing=smoothing, **kwargs)

    def build(self):
        r_hat = cp.Parameter(self.n, name="expected_returns")
        w = cp.Variable(self.n, name="weights")
        risk = cp.sum_squares(self.chol.T @ w)  # = w' Sigma w
        constraints = [cp.sum(w) == 1] + ([w >= 0] if self.long_only else [])
        problem = cp.Problem(cp.Minimize(-r_hat @ w + (self.risk_aversion / 2) * risk), constraints)
        return ProblemSpec(problem, predicted=r_hat, decision=w)

    def task_cost(self, w, r, ctx):
        risk = ((w @ self._chol_t) ** 2).sum(-1)
        return -(w * r).sum(-1) + (self.risk_aversion / 2) * risk
