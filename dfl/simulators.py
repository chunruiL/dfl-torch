"""Synthetic data generators. Each returns a DFLDataset; register new ones in SIMULATORS
or reference them in a config as "my_module:my_function"."""

from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Normal

from .data import DFLDataset
from .utils import import_object

F64 = torch.float64


def heteroskedastic_demand(
    n_instances: int = 1000,
    n_entities: int = 10,
    budget_ratio=(0.9, 1.3),
    base_level: float = 10.0,
    drift: float = 0.0,
    quantile_level: float | None = None,
    seed: int = 0,
) -> DFLDataset:
    """Per-entity demand with features x = (x1, x2) ~ U(-2, 2)^2:

        d = max(0, mu(x) + s(x) eps),  mu = level_k + 4 sin(1.5 x1) + 2 x2,  s = 0.5 + 2.5 sigmoid(3 x2)

    Budget per instance: U(budget_ratio) * sum_i mu_i. drift: base level grows by `drift` per
    instance (non-stationary data for online learning). References: the true conditional
    mean and, if quantile_level is given, the true conditional quantile.
    """
    g = torch.Generator().manual_seed(seed)
    x = 4.0 * torch.rand(n_instances, n_entities, 2, generator=g, dtype=F64) - 2.0
    level = base_level + drift * torch.arange(n_instances, dtype=F64).unsqueeze(1)
    mu = level + 4.0 * torch.sin(1.5 * x[..., 0]) + 2.0 * x[..., 1]
    s = 0.5 + 2.5 * torch.sigmoid(3.0 * x[..., 1])
    d = (mu + s * torch.randn(n_instances, n_entities, generator=g, dtype=F64)).clamp(min=0)
    lo, hi = budget_ratio
    budget = (lo + (hi - lo) * torch.rand(n_instances, generator=g, dtype=F64)) * mu.sum(-1)
    refs = {"true conditional mean": mu.clamp(min=0)}
    if quantile_level is not None:
        q = Normal(0.0, 1.0).icdf(torch.tensor(float(quantile_level), dtype=F64))
        refs[f"true conditional {quantile_level:g}-quantile"] = (mu + s * q).clamp(min=0)
    return DFLDataset(x, d, {"budget": budget}, refs, meta={"simulator": "heteroskedastic_demand"})


def portfolio_returns(
    n_instances: int = 1000,
    n_assets: int = 8,
    n_features: int = 5,
    n_factors: int = 2,
    noise_scale: float = 1.0,
    seed: int = 0,
) -> DFLDataset:
    """Asset returns driven nonlinearly by market features:

        r = mu(x) + eps,  mu_j(x) = 0.01 * (1 + tanh((B x)_j) + 0.5 ((B x)_j^2 - 1)),  eps ~ N(0, Sigma)

    with a factor covariance Sigma = F F' + diag(sigma^2), stored in meta["covariance"].
    """
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n_assets, n_features)) / np.sqrt(n_features)
    F = 0.02 * rng.normal(size=(n_assets, n_factors))
    cov = F @ F.T + np.diag(rng.uniform(0.01, 0.03, n_assets) ** 2)
    X = rng.normal(size=(n_instances, n_features))
    a = X @ B.T
    mu = 0.01 * (1 + np.tanh(a) + 0.5 * (a**2 - 1))
    eps = noise_scale * rng.multivariate_normal(np.zeros(n_assets), cov, size=n_instances)
    return DFLDataset(
        X, mu + eps, references={"true conditional mean": mu}, meta={"simulator": "portfolio_returns", "covariance": cov}
    )


SIMULATORS = {"heteroskedastic_demand": heteroskedastic_demand, "portfolio_returns": portfolio_returns}


def get_simulator(name: str):
    return SIMULATORS[name] if name in SIMULATORS else import_object(name)
