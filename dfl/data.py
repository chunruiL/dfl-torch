"""Datasets for decision-focused learning.

A dataset is a set of instances (rounds, days, scenarios...). Instance k has
  X[k]        features known at decision time
              (n_entities, n_features) if every entity has its own features, else (n_features,)
  Y[k]        true value of the uncertain parameter, revealed after the decision (the target)
  context[k]  other problem parameters known at decision time (budget, costs, ...)

Sources: simulators, CSV (long or wide layout) and .npz files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

F64 = torch.float64


@dataclass
class DFLDataset:
    X: torch.Tensor
    Y: torch.Tensor
    context: dict[str, torch.Tensor] = field(default_factory=dict)
    references: dict[str, torch.Tensor] = field(default_factory=dict)  # optional plug-in predictions
    meta: dict = field(default_factory=dict)  # anything else (e.g. a covariance matrix)
    oracle_cost: torch.Tensor | None = None  # filled in by attach_oracle

    def __post_init__(self):
        self.X, self.Y = _tensor(self.X), _tensor(self.Y)
        self.context = {k: _tensor(v) for k, v in self.context.items()}
        self.references = {k: _tensor(v) for k, v in self.references.items()}
        n = len(self.X)
        for name, t in [("Y", self.Y), *self.context.items(), *self.references.items()]:
            if len(t) != n:
                raise ValueError(f"{name} has {len(t)} instances but X has {n}")

    def __len__(self):
        return len(self.X)

    def subset(self, idx) -> DFLDataset:
        idx = torch.as_tensor(idx, dtype=torch.long)
        return DFLDataset(
            X=self.X[idx],
            Y=self.Y[idx],
            context={k: v[idx] for k, v in self.context.items()},
            references={k: v[idx] for k, v in self.references.items()},
            meta=self.meta,
            oracle_cost=None if self.oracle_cost is None else self.oracle_cost[idx],
        )

    def batch(self, idx) -> dict:
        idx = torch.as_tensor(idx, dtype=torch.long)
        return {
            "x": self.X[idx],
            "y": self.Y[idx],
            "context": {k: v[idx] for k, v in self.context.items()},
            "oracle_cost": None if self.oracle_cost is None else self.oracle_cost[idx],
        }


def split(ds: DFLDataset, fractions: dict, seed: int = 0, shuffle: bool = True) -> dict[str, DFLDataset]:
    """Split instances into named parts, e.g. {"train": 0.6, "val": 0.2, "test": 0.2}.
    shuffle=False keeps time order (first part first)."""
    n = len(ds)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(n)
    total = sum(fractions.values())
    parts, start = {}, 0
    names = list(fractions)
    for i, name in enumerate(names):
        end = n if i == len(names) - 1 else start + int(round(n * fractions[name] / total))
        parts[name] = ds.subset(order[start:end])
        start = end
    return parts


# ---------------------------------------------------------------------------- loaders
def load_csv(
    path: str | Path,
    feature_cols: list[str],
    target_col: str | None = None,
    target_cols: list[str] | None = None,
    layout: str = "long",
    instance_col: str | None = None,
    entity_col: str | None = None,
    context_cols: dict[str, str] | None = None,
) -> DFLDataset:
    """Read a CSV.

    layout="long": one row per (instance, entity). Needs instance_col, entity_col and
        target_col. X is (N, n_entities, n_features), Y is (N, n_entities). A context column
        that is constant within an instance becomes one value per instance, otherwise one
        value per entity.
    layout="wide": one row per instance. Needs target_cols. X is (N, n_features), Y is (N, k).
    context_cols maps the problem's context names to column names, e.g. {"budget": "B"}.
    """
    df = pd.read_csv(path)
    context_cols = context_cols or {}
    _require(df, feature_cols + list(context_cols.values()), path)
    if layout == "wide":
        if not target_cols:
            raise ValueError("layout 'wide' needs target_cols")
        _require(df, target_cols, path)
        X = df[feature_cols].to_numpy(float)
        Y = df[target_cols].to_numpy(float)
        context = {name: df[col].to_numpy(float) for name, col in context_cols.items()}
        return DFLDataset(X, Y, context, meta={"source": str(path), "target_names": target_cols})
    if layout != "long":
        raise ValueError(f"unknown layout {layout!r} (use 'long' or 'wide')")
    if not (instance_col and entity_col and target_col):
        raise ValueError("layout 'long' needs instance_col, entity_col and target_col")
    _require(df, [instance_col, entity_col, target_col], path)
    df = df.sort_values([instance_col, entity_col], kind="stable")
    sizes = df.groupby(instance_col, sort=False).size()
    if sizes.nunique() != 1:
        raise ValueError(f"every instance needs the same entities; got group sizes {sorted(sizes.unique())}")
    N, n = len(sizes), int(sizes.iloc[0])
    entities = df[entity_col].to_numpy().reshape(N, n)
    if not (entities == entities[0]).all():
        raise ValueError("every instance needs the same set of entities")
    X = df[feature_cols].to_numpy(float).reshape(N, n, len(feature_cols))
    Y = df[target_col].to_numpy(float).reshape(N, n)
    context = {}
    for name, col in context_cols.items():
        v = df[col].to_numpy(float).reshape(N, n)
        context[name] = v[:, 0] if np.allclose(v, v[:, :1]) else v
    meta = {"source": str(path), "entities": entities[0].tolist(), "instances": sizes.index.tolist()}
    return DFLDataset(X, Y, context, meta=meta)


def save_csv_long(ds: DFLDataset, path: str | Path, feature_names=None, target_name="target"):
    """Write a per-entity dataset in the long layout load_csv reads."""
    N, n, f = ds.X.shape
    feature_names = feature_names or [f"x{j + 1}" for j in range(f)]
    df = pd.DataFrame(ds.X.reshape(N * n, f).numpy(), columns=feature_names)
    df.insert(0, "entity", np.tile(np.arange(n), N))
    df.insert(0, "instance", np.repeat(np.arange(N), n))
    df[target_name] = ds.Y.reshape(-1).numpy()
    for name, v in ds.context.items():
        df[name] = (v.unsqueeze(1).expand(N, n) if v.dim() == 1 else v).reshape(-1).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_npz(path: str | Path) -> DFLDataset:
    """Arrays X, Y, and optionally context_<name>, reference_<name>."""
    z = np.load(path)
    ctx = {k[len("context_") :]: z[k] for k in z.files if k.startswith("context_")}
    refs = {k[len("reference_") :]: z[k] for k in z.files if k.startswith("reference_")}
    return DFLDataset(z["X"], z["Y"], ctx, refs, meta={"source": str(path)})


def load_data(cfg: dict, seed: int = 0) -> DFLDataset:
    from .simulators import get_simulator

    source = cfg.get("source", "simulator")
    if source == "simulator":
        return get_simulator(cfg["simulator"])(**(cfg.get("params") or {}), seed=seed)
    if source == "csv":
        keys = ("feature_cols", "target_col", "target_cols", "layout", "instance_col", "entity_col", "context_cols")
        return load_csv(cfg["path"], **{k: cfg[k] for k in keys if k in cfg})
    if source == "npz":
        return load_npz(cfg["path"])
    raise ValueError(f"unknown data source {source!r} (use simulator, csv or npz)")


def _tensor(v) -> torch.Tensor:
    if torch.is_tensor(v):
        return v.to(F64)
    return torch.tensor(np.array(v, dtype=float), dtype=F64)  # copy: pandas arrays may be read-only


def _require(df, cols, path):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}; available: {list(df.columns)}")
