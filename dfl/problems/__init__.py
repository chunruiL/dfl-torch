from __future__ import annotations

import inspect

from ..utils import import_object
from .base import DecisionProblem, ProblemSpec, RecourseSpec, TwoStageProblem
from .portfolio import MeanVariancePortfolio
from .resource_allocation import AllocationWithTransfers, ResourceAllocation, greedy_fill

PROBLEMS = {
    "resource_allocation": ResourceAllocation,
    "allocation_with_transfers": AllocationWithTransfers,
    "portfolio": MeanVariancePortfolio,
}


def build_problem(cfg: dict, dataset) -> DecisionProblem:
    """cfg = {"name": <registered name or "module:Class">, "params": {...}}.

    String values "data:<key>" are read from dataset.meta (e.g. a covariance matrix the
    simulator generated). If the class takes `n` and it is not given, it is inferred from
    the size of the prediction target.
    """
    name = cfg["name"]
    cls = PROBLEMS[name] if name in PROBLEMS else import_object(name)
    params = {}
    for k, v in (cfg.get("params") or {}).items():
        if isinstance(v, str) and v.startswith("data:"):
            key = v[len("data:") :]
            if key not in dataset.meta:
                raise KeyError(f"problem parameter {k!r} refers to dataset meta {key!r}, which the data does not have")
            v = dataset.meta[key]
        params[k] = v
    if "n" in inspect.signature(cls).parameters and "n" not in params:
        params["n"] = int(dataset.Y.shape[-1])
    return cls(**params)


__all__ = [
    "PROBLEMS",
    "build_problem",
    "DecisionProblem",
    "TwoStageProblem",
    "ProblemSpec",
    "RecourseSpec",
    "ResourceAllocation",
    "AllocationWithTransfers",
    "MeanVariancePortfolio",
    "greedy_fill",
]
