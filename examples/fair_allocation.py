"""Example of a user-defined decision problem (exponential cone, not an LP or QP).

Split a budget B among n entities to maximize proportional fairness weighted by each
entity's (unknown) demand d_i:

    decision layer:  max_z  sum_i d_hat_i log(z_i)    s.t. sum_i z_i <= B,  z_i >= floor
    task cost:       -sum_i d_i log(z_i)               (true demand d)

Use it from a config with  problem: {name: "examples.fair_allocation:FairAllocation"}.
"""

import cvxpy as cp
import torch

from dfl import DecisionProblem, ProblemSpec


class FairAllocation(DecisionProblem):
    def __init__(self, n: int, budget=None, floor: float = 1e-2, **kwargs):
        self.n, self.floor = n, floor
        super().__init__(context_defaults={"budget": budget}, **kwargs)

    def build(self) -> ProblemSpec:
        weight = cp.Parameter(self.n, nonneg=True, name="demand")  # receives the prediction
        budget = cp.Parameter(nonneg=True, name="budget")  # known context
        z = cp.Variable(self.n, name="allocation")
        problem = cp.Problem(cp.Maximize(weight @ cp.log(z)), [cp.sum(z) <= budget, z >= self.floor])
        return ProblemSpec(problem, predicted=weight, decision=z, context={"budget": budget})

    def postprocess(self, z):
        return z.clamp(min=self.floor)

    def task_cost(self, z, y, ctx):
        return -(y * torch.log(z)).sum(-1)
