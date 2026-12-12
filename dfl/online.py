"""Online predict-then-optimize loop with three training signals.

Each round t:
  1. observe features x_t and budget B_t
  2. predict demand d_hat_t = f_theta(x_t) and allocate z_t = z*(d_hat_t) with the layer
  3. demand d_t is revealed: pay realized_cost(z_t, d_t); log regret against hindsight
  4. add the round to a sliding window and take gradient steps on theta

Training signals (`method`):
  "mse"    two-stage: fit demand with squared loss, ignore the decision
  "dfl"    decision-focused: minimize realized_cost(z*(f_theta(x)), d), differentiating
           through the optimization with cvxpylayers
  "hybrid" dfl + mse_weight * mse  (the MSE term regularizes and stabilizes)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch.distributions import Normal

from .allocation import AllocationLayer, hindsight_allocation, realized_cost
from .data import Round, stack

METHODS = ("mse", "dfl", "hybrid")


@dataclass
class OnlineConfig:
    method: str = "dfl"
    lr: float = 5e-3
    steps_per_round: int = 1
    batch_rounds: int = 32  # rounds per minibatch drawn from the window (newest always included)
    window: int = 200  # sliding window of past rounds used for updates
    mse_weight: float = 0.1  # weight of the MSE term for "hybrid"
    seed: int = 0


def training_loss(method, model, layer, batch, p, h, mse_weight=0.1, use_fallback=False):
    d_hat = model(batch["x"])
    mse = ((d_hat - batch["d"]) ** 2).mean()
    if method == "mse":
        return mse
    z = layer(d_hat, p, h, batch["B"], use_fallback=use_fallback)
    decision = realized_cost(z, batch["d"], p, h).mean() / d_hat.shape[-1]  # per entity
    if method == "dfl":
        return decision
    if method == "hybrid":
        return decision + mse_weight * mse
    raise ValueError(f"unknown method {method!r}")


def pretrain_mse(model, rounds: list[Round], epochs: int = 300, lr: float = 1e-2):
    """Warm start on historical data with squared loss (shared by every method)."""
    batch = stack(rounds)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(batch["x"]) - batch["d"]) ** 2).mean()
        loss.backward()
        opt.step()
    return model


def run_online(model, layer: AllocationLayer, stream: list[Round], p, h, cfg: OnlineConfig):
    """Run the online protocol on `stream`. Returns per-round logs (lists of floats)."""
    gen = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    window: list[Round] = []
    log = {"cost": [], "oracle_cost": [], "regret": [], "pred_mse": [], "loss": [], "solver_fallbacks": 0}

    for r in stream:
        # 1-2. decide with the current model (no gradient needed to act)
        with torch.no_grad():
            d_hat = model(r.x.unsqueeze(0))
            z = layer(d_hat, p, h, r.B.unsqueeze(0))
        # 3. demand revealed
        d = r.d.unsqueeze(0)
        cost = realized_cost(z, d, p, h).item()
        oracle = realized_cost(hindsight_allocation(d, p, r.B.unsqueeze(0)), d, p, h).item()
        log["cost"].append(cost)
        log["oracle_cost"].append(oracle)
        log["regret"].append(cost - oracle)
        log["pred_mse"].append(((d_hat - d) ** 2).mean().item())

        # 4. update
        window.append(r)
        window = window[-cfg.window :]
        loss_val = float("nan")
        for _ in range(cfg.steps_per_round):
            k = min(cfg.batch_rounds, len(window))
            idx = torch.randperm(len(window) - 1, generator=gen)[: k - 1].tolist() + [len(window) - 1]
            batch = stack([window[i] for i in idx])
            opt.zero_grad()
            try:
                loss = training_loss(cfg.method, model, layer, batch, p, h, cfg.mse_weight)
                loss.backward()
            except RuntimeError:
                # The fast solver could not differentiate some problem in the batch:
                # redo this step with the robust backend.
                opt.zero_grad()
                loss = training_loss(cfg.method, model, layer, batch, p, h, cfg.mse_weight, use_fallback=True)
                loss.backward()
                log["solver_fallbacks"] += 1
            opt.step()
            loss_val = loss.item()
        log["loss"].append(loss_val)
    return log


@torch.no_grad()
def evaluate(predict, layer: AllocationLayer, rounds: list[Round], p, h) -> dict[str, float]:
    """Average decision quality of a point predictor `predict(batch) -> d_hat` on held-out rounds."""
    batch = stack(rounds)
    d_hat = predict(batch)
    z = layer(d_hat, p, h, batch["B"])
    cost = realized_cost(z, batch["d"], p, h)
    oracle = realized_cost(hindsight_allocation(batch["d"], p, batch["B"]), batch["d"], p, h)
    return {
        "cost": cost.mean().item(),
        "oracle_cost": oracle.mean().item(),
        "regret": (cost - oracle).mean().item(),
        "relative_regret": ((cost - oracle).sum() / oracle.sum()).item(),
        "pred_mse": ((d_hat - batch["d"]) ** 2).mean().item(),
    }


def reference_predictors(p, h):
    """Plug-in predictors that know the true demand distribution (upper references)."""
    q = Normal(0.0, 1.0).icdf(torch.as_tensor(p / (p + h), dtype=torch.float64))
    return {
        "true mean (best MSE)": lambda b: b["mu"],
        "true critical quantile": lambda b: (b["mu"] + b["s"] * q).clamp(min=0),
    }


def run_methods(base_model, layer, stream, test, p, h, methods=METHODS, **cfg_kwargs):
    """Copy the (pre-trained) base model for each method, run online, evaluate on test."""
    results = {}
    for m in methods:
        model = copy.deepcopy(base_model)
        cfg = OnlineConfig(method=m, **cfg_kwargs)
        log = run_online(model, layer, stream, p, h, cfg)
        results[m] = {"online": log, "test": evaluate(lambda b: model(b["x"]), layer, test, p, h), "model": model}
    return results
