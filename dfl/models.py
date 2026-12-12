"""Prediction layers.

Two shapes of data are handled automatically:
  * per-entity: X (N, n, f) and Y (N, n): one network maps each entity's f features to its
    value (the 2 -> 4 -> 3 -> 1 network of the sketch, shared by all entities);
  * global: X (N, f) and Y (N, k): one network maps the instance's features to all k values.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .utils import import_object

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU, "softplus": nn.Softplus, "gelu": nn.GELU}


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=(4, 3), activation="tanh", nonneg_output=False):
        super().__init__()
        layers, width = [], in_dim
        for h in hidden:
            layers += [nn.Linear(width, h), ACTIVATIONS[activation]()]
            width = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(width, out_dim)
        self.nonneg_output = nonneg_output

    def forward(self, x):
        y = self.out(self.body(x))
        return nn.functional.softplus(y) if self.nonneg_output else y

    @torch.no_grad()
    def init_output_bias(self, target_mean: torch.Tensor):
        b = torch.as_tensor(target_mean, dtype=self.out.bias.dtype).expand_as(self.out.bias)
        if self.nonneg_output:
            b = torch.log(torch.expm1(b.clamp(min=1e-3)))  # inverse softplus
        self.out.bias.copy_(b)


class Predictor(nn.Module):
    """Wraps an MLP so that it maps X batches to Y-shaped predictions."""

    def __init__(self, net: MLP, per_entity: bool, y_shape: tuple[int, ...]):
        super().__init__()
        self.net, self.per_entity, self.y_shape = net, per_entity, tuple(y_shape)

    def forward(self, x):
        if self.per_entity:
            return self.net(x).squeeze(-1)
        return self.net(x.reshape(len(x), -1)).reshape(len(x), *self.y_shape)


def build_model(cfg: dict, train) -> nn.Module:
    """cfg = {"name": "mlp" | "linear" | "module:Class", "params": {...}}.

    MLP params: hidden (list of widths), activation, nonneg_output, per_entity ("auto"),
    init_bias_from_data (start predictions at the training mean; default true).
    A custom class is called as Class(x_shape=..., y_shape=..., **params).
    """
    name, params = cfg.get("name", "mlp"), dict(cfg.get("params") or {})
    x_shape, y_shape = tuple(train.X.shape[1:]), tuple(train.Y.shape[1:])
    if name not in ("mlp", "linear"):
        return import_object(name)(x_shape=x_shape, y_shape=y_shape, **params)
    if name == "linear":
        params["hidden"] = []
    per_entity = params.pop("per_entity", "auto")
    if per_entity == "auto":
        per_entity = len(x_shape) == 2 and len(y_shape) == 1 and x_shape[0] == y_shape[0]
    init_bias = params.pop("init_bias_from_data", True)
    if per_entity:
        net = MLP(x_shape[-1], 1, **params)
        target_mean = train.Y.mean()
    else:
        net = MLP(math.prod(x_shape), math.prod(y_shape), **params)
        target_mean = train.Y.reshape(len(train.Y), -1).mean(0)
    if init_bias:
        net.init_output_bias(target_mean)
    return Predictor(net, per_entity, y_shape).to(torch.float64)
