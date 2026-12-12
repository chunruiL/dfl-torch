"""Offline (epochs over a training set) and online (instance by instance) training."""

from __future__ import annotations

import copy
import math

import cvxpy as cp
import torch

from .data import DFLDataset
from .evaluate import evaluate_model
from .losses import get_loss

SOLVER_ERRORS = (RuntimeError, cp.error.SolverError)


def train_step(model, problem, batch, method, cfg, opt, stats) -> float:
    """One gradient step. If the default solver backend cannot solve or differentiate some
    problem in the batch, the step is redone with the robust fallback backend."""
    loss_fn = get_loss(method)
    opt.zero_grad()
    try:
        loss = loss_fn(model, problem, batch, cfg)
        loss.backward()
    except SOLVER_ERRORS:
        opt.zero_grad()
        with problem.fallback():
            loss = loss_fn(model, problem, batch, cfg)  # a second failure is a real error: raise it
            loss.backward()
        stats["solver_fallbacks"] += 1
    opt.step()
    return loss.item()


def _val_criterion(metrics, method, cfg):
    select_by = cfg.get("select_by", "val_regret")
    if select_by == "val_regret":
        return metrics["regret"]
    if select_by == "val_loss":
        w = cfg.get("mse_weight", 0.1)
        return {"mse": metrics["mse"], "dfl": metrics["regret"], "hybrid": metrics["regret"] + w * metrics["mse"]}.get(
            method, metrics["regret"]
        )
    if select_by == "last":
        return -math.inf  # every epoch "improves": keep the last one
    raise ValueError(f"unknown select_by {select_by!r} (val_regret, val_loss or last)")


def train_offline(model, problem, train: DFLDataset, val: DFLDataset, method: str, cfg: dict, seed: int = 0) -> dict:
    """Mini-batch training; keeps the epoch with the best validation criterion."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 5e-3), weight_decay=cfg.get("weight_decay", 0.0))
    bs = cfg.get("batch_size", 32)
    hist = {"epoch": [], "train_loss": [], "val_regret": [], "val_mse": [], "solver_fallbacks": 0}
    m = evaluate_model(model, problem, val)
    best, best_state = _val_criterion(m, method, cfg), copy.deepcopy(model.state_dict())
    hist["epoch"].append(0), hist["train_loss"].append(float("nan"))
    hist["val_regret"].append(m["regret"]), hist["val_mse"].append(m["mse"])
    for epoch in range(1, cfg.get("epochs", 20) + 1):
        perm = torch.randperm(len(train), generator=gen)
        losses = [train_step(model, problem, train.batch(perm[i : i + bs]), method, cfg, opt, hist) for i in range(0, len(train), bs)]
        m = evaluate_model(model, problem, val)
        hist["epoch"].append(epoch), hist["train_loss"].append(sum(losses) / len(losses))
        hist["val_regret"].append(m["regret"]), hist["val_mse"].append(m["mse"])
        crit = _val_criterion(m, method, cfg)
        if crit <= best:
            best, best_state = crit, copy.deepcopy(model.state_dict())
            hist["best_epoch"] = epoch
    model.load_state_dict(best_state)
    hist.setdefault("best_epoch", 0)
    return hist


def train_online(model, problem, stream: DFLDataset, method: str, cfg: dict, seed: int = 0) -> dict:
    """Each instance: decide with the current model, observe the truth and pay the cost, then
    take gradient steps on a minibatch from a sliding window of past instances."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 5e-3))
    window, bs, steps = cfg.get("window", 200), cfg.get("batch_size", 32), cfg.get("steps_per_round", 1)
    log = {"cost": [], "oracle_cost": [], "regret": [], "mse": [], "solver_fallbacks": 0}
    for t in range(len(stream)):
        b = stream.batch([t])
        with torch.no_grad():
            y_hat = model(b["x"])
            ctx = problem.resolve_context(b["context"], 1)
            cost = problem.task_cost(problem.decide(y_hat, ctx), b["y"], ctx).item()
        oracle = b["oracle_cost"].item()
        log["cost"].append(cost), log["oracle_cost"].append(oracle), log["regret"].append(cost - oracle)
        log["mse"].append(((y_hat - b["y"]) ** 2).mean().item())
        lo = max(0, t + 1 - window)
        for _ in range(steps):
            k = min(bs, t + 1 - lo)
            idx = (lo + torch.randperm(t - lo, generator=gen)[: k - 1]).tolist() + [t]  # newest always in
            train_step(model, problem, stream.batch(idx), method, cfg, opt, log)
    return log


def pretrain_mse(model, train: DFLDataset, epochs: int, lr: float = 1e-2, batch_size: int | None = None, seed: int = 0):
    """Shared warm start with squared loss (no solver calls)."""
    if epochs <= 0:
        return model
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    bs = batch_size or len(train)
    for _ in range(epochs):
        perm = torch.randperm(len(train), generator=gen)
        for i in range(0, len(train), bs):
            b = train.batch(perm[i : i + bs])
            opt.zero_grad()
            ((model(b["x"]) - b["y"]) ** 2).mean().backward()
            opt.step()
    return model
