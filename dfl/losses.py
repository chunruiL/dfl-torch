"""Training signals. A loss is fn(model, problem, batch, cfg) -> scalar tensor.

Add your own with @register_loss("name") (in your module) and list it under training.methods
(as "my_module:my_loss" if it is not registered in this process).
"""

from __future__ import annotations

from .utils import import_object

LOSSES = {}


def register_loss(name):
    def deco(fn):
        LOSSES[name] = fn
        return fn

    return deco


def get_loss(name):
    return LOSSES[name] if name in LOSSES else import_object(name)


def _mse(y_hat, y):
    return ((y_hat - y) ** 2).mean()


def _regret(model_out, problem, batch):
    y, n = batch["y"], len(batch["y"])
    ctx = problem.resolve_context(batch["context"], n)
    z = problem.decide(model_out, ctx)
    cost = problem.task_cost(z, y, ctx)
    # Subtracting the oracle cost does not change the gradient; it makes the value a regret.
    return (cost - batch["oracle_cost"]).mean() if batch.get("oracle_cost") is not None else cost.mean()


@register_loss("mse")
def mse_loss(model, problem, batch, cfg):
    """Accuracy-based (two-stage) training: fit the uncertain parameter with squared loss."""
    return _mse(model(batch["x"]), batch["y"])


@register_loss("dfl")
def dfl_loss(model, problem, batch, cfg):
    """Decision-focused training: regret of the decisions the predictions lead to,
    differentiated through the decision layer (and the recourse layer, if any)."""
    return _regret(model(batch["x"]), problem, batch)


@register_loss("hybrid")
def hybrid_loss(model, problem, batch, cfg):
    """Regret plus a small squared-loss term (stabilizes and regularizes DFL)."""
    y_hat = model(batch["x"])
    return _regret(y_hat, problem, batch) + cfg.get("mse_weight", 0.1) * _mse(y_hat, batch["y"])
