"""Config-driven experiment: same data, same starting model, several training methods.

    python -m dfl configs/resource_allocation.yaml [--set training.epochs=5 ...]

Writes <output>/summary.md, results.json, curves.png (and models/ if save_models is true).
"""

from __future__ import annotations

import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from .data import load_data, split
from .evaluate import attach_oracle, evaluate_model, evaluate_predictions
from .models import build_model
from .problems import build_problem
from .train import pretrain_mse, train_offline, train_online
from .utils import merged

LABELS = {"mse": "Two-stage (MSE)", "dfl": "Decision-focused", "hybrid": "Hybrid (DFL + MSE)"}
# Categorical palette, assigned in the fixed order of training.methods (validated for color-vision deficiency).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def run_seed(cfg: dict, seed: int) -> dict:
    torch.manual_seed(seed)
    tcfg = cfg.get("training", {})
    mode = tcfg.get("mode", "offline")
    data = load_data(cfg["data"], seed=seed)
    problem = build_problem(cfg["problem"], data)
    if tuple(data.Y.shape[1:]) != problem.target_shape:
        raise ValueError(f"data targets have shape {tuple(data.Y.shape[1:])}, problem expects {problem.target_shape}")

    if mode == "offline":
        parts = split(data, cfg["data"].get("split", {"train": 0.6, "val": 0.2, "test": 0.2}), seed=seed,
                      shuffle=cfg["data"].get("shuffle", True))
        train, val, test = parts["train"], parts["val"], parts["test"]
        warm = train
    elif mode == "online":
        n = len(data)
        n_hist, n_test = int(round(tcfg.get("history", 0.05) * n)), int(round(tcfg.get("test", 0.2) * n))
        warm, train, test = data.subset(range(n_hist)), data.subset(range(n_hist, n - n_test)), data.subset(range(n - n_test, n))
        val = None
    else:
        raise ValueError(f"unknown training.mode {mode!r} (offline or online)")
    for ds in (train, val, test):
        if ds is not None:
            attach_oracle(problem, ds)

    base = build_model(cfg.get("model", {"name": "mlp"}), warm)
    pretrain_mse(base, warm, tcfg.get("warm_start_epochs", 0), lr=tcfg.get("warm_start_lr", 1e-2),
                 batch_size=tcfg.get("batch_size"), seed=seed)

    out = {"methods": {}, "references": {}, "sizes": {"train": len(train), "test": len(test)}}
    for method in tcfg.get("methods", ["mse", "dfl", "hybrid"]):
        mcfg = merged(tcfg, (tcfg.get("overrides") or {}).get(method))
        model = copy.deepcopy(base)
        t0 = time.time()
        if mode == "offline":
            hist = train_offline(model, problem, train, val, method, mcfg, seed=seed)
        else:
            hist = train_online(model, problem, train, method, mcfg, seed=seed)
        out["methods"][method] = {"history": hist, "test": evaluate_model(model, problem, test), "seconds": time.time() - t0}
        if cfg.get("save_models"):
            path = Path(cfg.get("output", "results")) / "models" / f"{method}_seed{seed}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
    out["references"]["MSE warm start only"] = evaluate_model(base, problem, test) if tcfg.get("warm_start_epochs") else None
    for name, pred in test.references.items():
        out["references"][f"plug-in {name}"] = evaluate_predictions(problem, test, pred)
    out["references"] = {k: v for k, v in out["references"].items() if v is not None}
    return out


def run_experiment(cfg: dict) -> dict:
    warnings.filterwarnings("ignore", module="cvxpy|diffcp|cvxpylayers|moreau")
    torch.set_default_dtype(torch.float64)
    out_dir = Path(cfg.get("output", f"results/{cfg.get('name', 'experiment')}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = cfg.get("seeds", [0])
    runs = []
    for seed in seeds:
        t0 = time.time()
        runs.append(run_seed(cfg, seed))
        print(f"seed {seed}: {time.time() - t0:.0f}s", flush=True)
    summary = summarize(cfg, runs)
    print("\n" + summary)
    (out_dir / "summary.md").write_text(f"# {cfg.get('name', 'experiment')}\n\n{summary}\n")
    (out_dir / "results.json").write_text(json.dumps({"config": cfg, "seeds": seeds, "runs": runs}, default=float))
    plot_curves(cfg, runs, out_dir / "curves.png")
    print(f"\nwrote {out_dir}/summary.md, results.json, curves.png")
    return {"runs": runs, "summary": summary}


def summarize(cfg: dict, runs: list[dict]) -> str:
    keys = [("cost", "decision cost ↓"), ("regret", "regret ↓"), ("normalized_regret", "normalized regret ↓"), ("mse", "prediction MSE")]
    methods = list(runs[0]["methods"])
    rows = {LABELS.get(m, m): [r["methods"][m]["test"] for r in runs] for m in methods}
    rows.update({f"[ref] {k}": [r["references"][k] for r in runs] for k in runs[0]["references"]})
    oracle = np.mean([r["methods"][methods[0]]["test"]["oracle_cost"] for r in runs])
    lines = [
        f"Test set, mean ± std over {len(runs)} seed(s); {runs[0]['sizes']['test']} test instances. "
        f"Perfect-information cost = {oracle:.4g}. Regret = decision cost − perfect-information cost.",
        "",
        "| predictor | " + " | ".join(label for _, label in keys) + " |",
        "|---|" + "---:|" * len(keys),
    ]
    for name, ms in rows.items():
        cells = []
        for k, _ in keys:
            v = np.array([m[k] for m in ms])
            cells.append(f"{v.mean():.4g} ± {v.std():.2g}" if len(v) > 1 else f"{v.mean():.4g}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    fb = {m: sum(r["methods"][m]["history"]["solver_fallbacks"] for r in runs) for m in methods}
    if any(fb.values()):
        lines += ["", f"Training steps redone with the fallback solver: {fb}"]
    return "\n".join(lines)


def plot_curves(cfg: dict, runs: list[dict], path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    online = cfg.get("training", {}).get("mode", "offline") == "online"
    methods = list(runs[0]["methods"])
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ends = {}
    for i, m in enumerate(methods):
        if online:
            reg = np.array([r["methods"][m]["history"]["regret"] for r in runs])
            y = (np.cumsum(reg, axis=1) / np.arange(1, reg.shape[1] + 1)).mean(0)
            x = np.arange(1, len(y) + 1)
        else:
            y = np.array([r["methods"][m]["history"]["val_regret"] for r in runs]).mean(0)
            x = np.array(runs[0]["methods"][m]["history"]["epoch"])
        ax.plot(x, y, color=COLORS[i % len(COLORS)], lw=2, label=LABELS.get(m, m))
        ends[m] = (x[-1], y[-1])
    lo, hi = ax.get_ylim()
    placed = []
    for m in sorted(ends, key=lambda k: ends[k][1]):  # direct labels, nudged apart
        xe, ye = ends[m]
        yl = ye if not placed else max(ye, placed[-1] + 0.06 * (hi - lo))
        placed.append(yl)
        ax.annotate(LABELS.get(m, m), xy=(xe, ye), xytext=(xe + 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0]), yl),
                    color=ink, fontsize=8.5, va="center", annotation_clip=False)
    ax.set_xlabel("instance (online round)" if online else "epoch", color=ink2)
    ax.set_ylabel("running average regret" if online else "validation regret", color=ink2)
    title = "Online regret" if online else "Validation regret during training"
    ax.set_title(f"{title} (lower is better), mean over {len(runs)} seed(s)", color=ink, fontsize=10, loc="left")
    ax.grid(axis="y", color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=len(methods), labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
