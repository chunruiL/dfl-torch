import cvxpy as cp
import numpy as np
import torch

from dfl import AllocationLayer, hindsight_allocation, realized_cost

torch.set_default_dtype(torch.float64)
N = 6


def _solve_direct(layer, d_hat, p, h, B):
    params = {prm.name(): prm for prm in layer.problem.parameters()}
    params["d_hat"].value, params["shortage_cost"].value = d_hat, p
    params["overage_cost"].value, params["budget"].value = h, B
    layer.problem.solve(solver=cp.CLARABEL)
    return next(v for v in layer.problem.variables() if v.name() == "allocation").value


def test_layer_matches_cvxpy():
    layer = AllocationLayer(N, gamma=0.05)
    rng = np.random.default_rng(0)
    p, h = rng.uniform(1, 5, N), rng.uniform(0.5, 2, N)
    for B in (100.0, 30.0):  # slack budget, binding budget
        d_hat = rng.uniform(5, 15, N)
        z = layer(torch.tensor(d_hat).unsqueeze(0), torch.tensor(p), torch.tensor(h), torch.tensor([B]))[0]
        np.testing.assert_allclose(z.numpy(), _solve_direct(layer, d_hat, p, h, B), atol=1e-4)
        assert z.sum().item() <= B + 1e-4


def test_gradient_matches_finite_differences():
    layer = AllocationLayer(N, gamma=0.05)
    p, h = torch.linspace(2, 6, N), torch.full((N,), 1.0)
    d = torch.linspace(8, 13, N).unsqueeze(0)
    B = torch.tensor([50.0])  # binding, with unequal p so the gradient is informative
    d_hat = (d + torch.linspace(-2, 2, N)).requires_grad_()

    def f(x):
        return realized_cost(layer(x, p, h, B), d, p, h).sum()

    f(d_hat).backward()
    eps, fd = 1e-4, torch.zeros(N)
    for i in range(N):
        e = torch.zeros_like(d_hat)
        e[0, i] = eps
        fd[i] = (f(d_hat.detach() + e) - f(d_hat.detach() - e)) / (2 * eps)
    np.testing.assert_allclose(d_hat.grad[0].numpy(), fd.numpy(), atol=5e-3)
    assert d_hat.grad.abs().sum() > 0


def test_hindsight_matches_lp():
    rng = np.random.default_rng(1)
    d, p, h, B = rng.uniform(0, 10, N), rng.uniform(1, 5, N), rng.uniform(0, 2, N), 25.0
    z = cp.Variable(N)
    lp = cp.Problem(cp.Minimize(p @ cp.pos(d - z) + h @ cp.pos(z - d)), [z >= 0, cp.sum(z) <= B])
    lp.solve()
    z_greedy = hindsight_allocation(torch.tensor(d).unsqueeze(0), torch.tensor(p), torch.tensor([B]))
    cost = realized_cost(z_greedy, torch.tensor(d), torch.tensor(p), torch.tensor(h)).item()
    assert abs(cost - lp.value) < 1e-5
