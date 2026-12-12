"""Demand predictor: the feed-forward network from the sketch.

    x = (x1, x2) --(W0, b0), sigma--> 4 units --(W1, b1), sigma--> 3 units --(W2, b2)--> y

One network is shared by all entities: entity i's feature vector x_i gives its predicted
demand y_i = d_hat_i. A softplus on the output keeps predicted demand non-negative.
"""

from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU, "softplus": nn.Softplus}


class DemandMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 2,
        hidden: tuple[int, ...] = (4, 3),
        activation: str = "tanh",
        nonneg_output: bool = True,
        init_output: float | None = None,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        width = in_dim
        for h in hidden:
            layers += [nn.Linear(width, h), ACTIVATIONS[activation]()]
            width = h
        self.out = nn.Linear(width, 1)
        self.body = nn.Sequential(*layers)
        self.nonneg_output = nonneg_output
        if init_output is not None:
            # Start predictions near a sensible demand level (softplus^-1 of init_output).
            with torch.no_grad():
                b = torch.as_tensor(float(init_output))
                self.out.bias.fill_(float(torch.log(torch.expm1(b))) if nonneg_output else float(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., n_entities, in_dim) -> predicted demand (..., n_entities)."""
        y = self.out(self.body(x)).squeeze(-1)
        return nn.functional.softplus(y) if self.nonneg_output else y
