import json

import numpy as np
import pandas as pd
import torch

from dfl import load_csv, run_experiment, save_csv_long, split
from dfl.simulators import heteroskedastic_demand


def test_csv_long_roundtrip(tmp_path):
    ds = heteroskedastic_demand(n_instances=7, n_entities=4, seed=0)
    path = tmp_path / "d.csv"
    save_csv_long(ds, path, target_name="demand")
    back = load_csv(path, feature_cols=["x1", "x2"], target_col="demand", layout="long",
                    instance_col="instance", entity_col="entity", context_cols={"budget": "budget"})
    assert torch.allclose(back.X, ds.X) and torch.allclose(back.Y, ds.Y)
    assert back.context["budget"].shape == (7,) and torch.allclose(back.context["budget"], ds.context["budget"])


def test_csv_wide(tmp_path):
    df = pd.DataFrame({"f1": [1.0, 2, 3], "f2": [0.0, 1, 0], "r1": [0.1, 0.2, 0.3], "r2": [1.0, 2, 3], "B": [5.0, 6, 7]})
    df.to_csv(tmp_path / "w.csv", index=False)
    ds = load_csv(tmp_path / "w.csv", feature_cols=["f1", "f2"], target_cols=["r1", "r2"], layout="wide", context_cols={"budget": "B"})
    assert ds.X.shape == (3, 2) and ds.Y.shape == (3, 2) and ds.context["budget"].tolist() == [5, 6, 7]


def test_split_partitions_instances():
    ds = heteroskedastic_demand(n_instances=50, n_entities=3, seed=0)
    parts = split(ds, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=1)
    assert [len(p) for p in parts.values()] == [30, 10, 10]
    rows = torch.cat([p.Y for p in parts.values()])
    assert torch.allclose(rows.sum(), ds.Y.sum())


def _tiny(cfg, tmp_path):
    cfg = dict(cfg, seeds=[0], output=str(tmp_path))
    cfg["training"] = dict(cfg["training"], epochs=1, warm_start_epochs=2)
    return cfg


def test_offline_pipeline(tmp_path):
    cfg = {
        "data": {"source": "simulator", "simulator": "heteroskedastic_demand", "params": {"n_instances": 60, "n_entities": 5}},
        "problem": {"name": "resource_allocation", "params": {"shortage_cost": 4.0, "overage_cost": 1.0}},
        "model": {"name": "mlp", "params": {"hidden": [4, 3], "nonneg_output": True}},
        "training": {"mode": "offline", "methods": ["mse", "dfl", "hybrid"]},
    }
    run_experiment(_tiny(cfg, tmp_path))
    res = json.loads((tmp_path / "results.json").read_text())
    assert set(res["runs"][0]["methods"]) == {"mse", "dfl", "hybrid"}
    assert (tmp_path / "curves.png").exists() and (tmp_path / "summary.md").exists()


def test_online_two_stage_pipeline(tmp_path):
    cfg = {
        "data": {"source": "simulator", "simulator": "heteroskedastic_demand", "params": {"n_instances": 40, "n_entities": 4}},
        "problem": {"name": "allocation_with_transfers", "params": {}},
        "model": {"name": "linear", "params": {"nonneg_output": True}},
        "training": {"mode": "online", "methods": ["mse", "dfl"], "history": 0.1, "test": 0.25},
    }
    run_experiment(_tiny(cfg, tmp_path))
    res = json.loads((tmp_path / "results.json").read_text())
    regret = res["runs"][0]["methods"]["dfl"]["history"]["regret"]
    assert len(regret) == 26 and np.all(np.isfinite(regret))


def test_custom_problem_by_import_path(tmp_path):
    cfg = {
        "data": {"source": "simulator", "simulator": "heteroskedastic_demand", "params": {"n_instances": 40, "n_entities": 4}},
        "problem": {"name": "examples.fair_allocation:FairAllocation", "params": {}},
        "model": {"name": "mlp", "params": {"nonneg_output": True}},
        "training": {"mode": "offline", "methods": ["dfl"]},
    }
    run_experiment(_tiny(cfg, tmp_path))
    assert (tmp_path / "results.json").exists()
