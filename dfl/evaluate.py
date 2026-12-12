from __future__ import annotations

import torch

from .data import DFLDataset


@torch.no_grad()
def attach_oracle(problem, ds: DFLDataset, chunk: int = 256) -> DFLDataset:
    """Compute, once, the cost of the perfect-information decision for every instance."""
    costs = []
    for start in range(0, len(ds), chunk):
        b = ds.batch(range(start, min(start + chunk, len(ds))))
        ctx = problem.resolve_context(b["context"], len(b["y"]))
        z = problem.oracle_decision(b["y"], ctx)
        costs.append(problem.task_cost(z, b["y"], ctx))
    ds.oracle_cost = torch.cat(costs)
    return ds


@torch.no_grad()
def evaluate_predictions(problem, ds: DFLDataset, y_hat: torch.Tensor, chunk: int = 256) -> dict[str, float]:
    """Decision quality of given predictions (N, ...) on a dataset with oracle costs attached."""
    costs = []
    for start in range(0, len(ds), chunk):
        idx = range(start, min(start + chunk, len(ds)))
        b = ds.batch(idx)
        ctx = problem.resolve_context(b["context"], len(b["y"]))
        z = problem.decide(y_hat[start : start + len(idx)], ctx)
        costs.append(problem.task_cost(z, b["y"], ctx))
    cost = torch.cat(costs)
    oracle = ds.oracle_cost
    return {
        "cost": cost.mean().item(),
        "oracle_cost": oracle.mean().item(),
        "regret": (cost - oracle).mean().item(),
        "normalized_regret": ((cost - oracle).sum() / oracle.abs().sum().clamp(min=1e-12)).item(),
        "mse": ((y_hat - ds.Y) ** 2).mean().item(),
    }


@torch.no_grad()
def evaluate_model(model, problem, ds: DFLDataset) -> dict[str, float]:
    model.eval()
    out = evaluate_predictions(problem, ds, model(ds.X))
    model.train()
    return out
