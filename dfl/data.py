"""Synthetic environment for online resource allocation with unknown demand.

Each round t:
  * every entity i shows a feature vector x_{t,i} = (x1, x2)
  * the budget B_t is announced
  * the decision maker allocates z_t, then the demand d_{t,i} is revealed

Demand model (heteroskedastic, so the mean is NOT the best point to plan with):

    d = max(0, mu(x) + s(x) * eps),   eps ~ N(0, 1)
    mu(x) = level_t + 4 sin(1.5 x1) + 2 x2     (expected demand)
    s(x)  = 0.5 + 2.5 * sigmoid(3 x2)           (volatility grows with x2)

With shortage cost p and overage cost h and a budget that does not bind, the best
allocation for entity i is the p/(p+h) quantile of its demand,
mu + s * Phi^{-1}(p/(p+h)), not the conditional mean that squared loss targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Round:
    x: torch.Tensor  # (n, feat_dim) features
    d: torch.Tensor  # (n,) realized demand (revealed after the decision)
    B: torch.Tensor  # () budget
    mu: torch.Tensor  # (n,) true expected demand (for diagnostics only)
    s: torch.Tensor  # (n,) true demand std before clipping (for diagnostics only)


class DemandSimulator:
    def __init__(
        self,
        n_entities: int = 10,
        shortage_cost: float | torch.Tensor = 4.0,
        overage_cost: float | torch.Tensor = 1.0,
        budget_ratio: tuple[float, float] = (0.9, 1.3),
        base_level: float = 10.0,
        drift: float = 0.0,
        seed: int = 0,
    ):
        """budget_ratio: B_t = U(lo, hi) * sum_i mu(x_{t,i}).
        drift: the base demand level grows by `drift` per round (non-stationarity)."""
        self.n = n_entities
        self.feat_dim = 2
        self.p = torch.as_tensor(shortage_cost, dtype=torch.float64).expand(n_entities).clone()
        self.h = torch.as_tensor(overage_cost, dtype=torch.float64).expand(n_entities).clone()
        self.budget_ratio = budget_ratio
        self.base_level = base_level
        self.drift = drift
        self.gen = torch.Generator().manual_seed(seed)

    def mean(self, x: torch.Tensor, t: int = 0) -> torch.Tensor:
        level = self.base_level + self.drift * t
        return level + 4.0 * torch.sin(1.5 * x[..., 0]) + 2.0 * x[..., 1]

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 + 2.5 * torch.sigmoid(3.0 * x[..., 1])

    def sample_round(self, t: int = 0) -> Round:
        x = 4.0 * torch.rand(self.n, self.feat_dim, generator=self.gen, dtype=torch.float64) - 2.0
        mu, s = self.mean(x, t), self.scale(x)
        eps = torch.randn(self.n, generator=self.gen, dtype=torch.float64)
        d = (mu + s * eps).clamp(min=0.0)
        lo, hi = self.budget_ratio
        ratio = lo + (hi - lo) * torch.rand((), generator=self.gen, dtype=torch.float64)
        return Round(x=x, d=d, B=ratio * mu.sum(), mu=mu, s=s)

    def sample_rounds(self, T: int, t0: int = 0) -> list[Round]:
        return [self.sample_round(t0 + t) for t in range(T)]


def stack(rounds: list[Round]) -> dict[str, torch.Tensor]:
    """Batch a list of rounds: x (b, n, f), d (b, n), B (b,), mu (b, n), s (b, n)."""
    return {k: torch.stack([getattr(r, k) for r in rounds]) for k in ("x", "d", "B", "mu", "s")}
