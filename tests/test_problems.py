import cvxpy as cp
import numpy as np
import pytest
import torch

from dfl import AllocationWithTransfers, DecisionProblem, MeanVariancePortfolio, ProblemSpec, ResourceAllocation

N = 6


def _direct_solve(problem: DecisionProblem, y, ctx):
    """Solve the decision problem with plain cvxpy (Clarabel) for one instance."""
    spec = problem.spec
    spec.predicted.value = y.numpy()
    for name, param in spec.context.items():
        param.value = ctx[name][0].numpy()
    spec.problem.solve(solver=cp.CLARABEL)
    return spec.decision.value


def test_allocation_layer_matches_cvxpy():
    prob = ResourceAllocation(N, shortage_cost=torch.linspace(1, 5, N).tolist(), overage_cost=1.0)
    rng = np.random.default_rng(0)
    for B in (100.0, 30.0):  # slack and binding budget
        y = torch.tensor(rng.uniform(5, 15, N))
        ctx = prob.resolve_context({"budget": torch.tensor([B])}, 1)
        z = prob.decide(y.unsqueeze(0), ctx)[0]
        np.testing.assert_allclose(z.numpy(), _direct_solve(prob, y, ctx), atol=1e-4)
        assert z.sum() <= B + 1e-4


def test_gradient_matches_finite_differences():
    prob = ResourceAllocation(N, shortage_cost=torch.linspace(2, 6, N).tolist(), overage_cost=1.0)
    d = torch.linspace(8, 13, N).unsqueeze(0)
    ctx = prob.resolve_context({"budget": torch.tensor([50.0])}, 1)  # binding budget
    y_hat = (d + torch.linspace(-2, 2, N)).requires_grad_()

    def f(x):
        return prob.task_cost(prob.decide(x, ctx), d, ctx).sum()

    f(y_hat).backward()
    eps, fd = 1e-4, torch.zeros(N)
    for i in range(N):
        e = torch.zeros_like(y_hat)
        e[0, i] = eps
        fd[i] = (f(y_hat.detach() + e) - f(y_hat.detach() - e)) / (2 * eps)
    np.testing.assert_allclose(y_hat.grad[0].numpy(), fd.numpy(), atol=5e-3)
    assert y_hat.grad.abs().sum() > 0


def test_allocation_oracle_matches_lp():
    rng = np.random.default_rng(1)
    d, p, h, B = rng.uniform(0, 10, N), rng.uniform(1, 5, N), rng.uniform(0, 2, N), 25.0
    z = cp.Variable(N)
    lp = cp.Problem(cp.Minimize(p @ cp.pos(d - z) + h @ cp.pos(z - d)), [z >= 0, cp.sum(z) <= B])
    lp.solve(solver=cp.CLARABEL)
    prob = ResourceAllocation(N, shortage_cost=p.tolist(), overage_cost=h.tolist(), budget=B)
    y = torch.tensor(d).unsqueeze(0)
    ctx = prob.resolve_context({}, 1)
    assert abs(prob.task_cost(prob.oracle_decision(y, ctx), y, ctx).item() - lp.value) < 1e-6


def test_recourse_layer_reduces_to_closed_form_without_transfers():
    """With prohibitive transfer cost, re-optimizing the recourse = paying shortage/leftover."""
    prob = AllocationWithTransfers(N, unit_cost=0.0, transfer_cost=1e3, shortage_cost=4.0, overage_cost=1.0)
    rng = np.random.default_rng(2)
    z = torch.tensor(rng.uniform(0, 15, (4, N)), requires_grad=True)
    y = torch.tensor(rng.uniform(0, 15, (4, N)))
    ctx = prob.resolve_context({"budget": torch.full((4,), 100.0)}, 4)
    q = prob.recourse_cost(z, y, ctx)
    closed = (4.0 * (y - z).clamp(min=0) + 1.0 * (z - y).clamp(min=0)).sum(-1)
    np.testing.assert_allclose(q.detach().numpy(), closed.detach().numpy(), rtol=1e-4, atol=1e-3)
    g_layer, = torch.autograd.grad(q.sum(), z)
    g_closed, = torch.autograd.grad(closed.sum(), z)
    np.testing.assert_allclose(g_layer.numpy(), g_closed.numpy(), atol=1e-3)


def test_transfers_help_and_match_lp():
    prob = AllocationWithTransfers(N, unit_cost=0.0, transfer_cost=0.5, shortage_cost=4.0, overage_cost=1.0)
    z = torch.tensor([[10.0, 0, 5, 5, 8, 2]])
    y = torch.tensor([[2.0, 6, 5, 5, 4, 6]])
    ctx = prob.resolve_context({"budget": torch.tensor([100.0])}, 1)
    q = prob.recourse_cost(z, y, ctx).item()
    no_transfer = (4.0 * (y - z).clamp(min=0) + 1.0 * (z - y).clamp(min=0)).sum().item()
    # 12 units surplus, 10 short. Without transfers: 4*10 + 1*12 = 52.
    # Best recourse: move 10 units (0.5 each) and keep 2 left over: 5 + 2 = 7.
    assert no_transfer == pytest.approx(52.0)
    assert q == pytest.approx(7.0, abs=1e-3)


def test_portfolio_matches_cvxpy():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(N, N))
    prob = MeanVariancePortfolio(N, covariance=A @ A.T / N + 0.1 * np.eye(N), risk_aversion=5.0)
    r = torch.tensor(rng.normal(size=N))
    w = prob.decide(r.unsqueeze(0), {})[0]
    np.testing.assert_allclose(w.detach().numpy(), _direct_solve(prob, r, {}), atol=1e-4)
    assert w.sum().item() == pytest.approx(1.0, abs=1e-6)


def test_non_dpp_problem_is_rejected():
    class Bad(DecisionProblem):
        def build(self):
            a, b = cp.Parameter(2, name="a"), cp.Parameter(2, name="b")
            z = cp.Variable(2)
            return ProblemSpec(cp.Problem(cp.Minimize(cp.sum_squares(z - cp.multiply(a, b)))), predicted=a, decision=z, context={"b": b})

    with pytest.raises(ValueError, match="DPP"):
        Bad()


def test_missing_context_is_reported():
    prob = ResourceAllocation(N)
    with pytest.raises(KeyError, match="budget"):
        prob.resolve_context({}, 1)
