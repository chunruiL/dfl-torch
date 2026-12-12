"""Compare two-stage (MSE) vs decision-focused training for online resource allocation.

    python run_experiment.py                      # defaults: 3 seeds, 400 online rounds
    python run_experiment.py --hidden 32 32 --drift 0.01 --seeds 5

Writes results/summary.md, results/results.json and results/online_regret.png.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from dfl import (
    METHODS,
    AllocationLayer,
    DemandMLP,
    DemandSimulator,
    evaluate,
    pretrain_mse,
    reference_predictors,
    run_methods,
)

LABELS = {"mse": "Two-stage (MSE)", "dfl": "Decision-focused", "hybrid": "Hybrid (DFL + MSE)"}
COLORS = {"mse": "#257de0", "dfl": "#f47230", "hybrid": "#00b894"}  # fixed categorical order
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--T", type=int, default=400, help="online rounds")
    a.add_argument("--n-entities", type=int, default=10)
    a.add_argument("--hidden", type=int, nargs="+", default=[4, 3], help="hidden widths (sketch: 4 3)")
    a.add_argument("--activation", default="tanh", choices=["sigmoid", "tanh", "relu", "softplus"])
    a.add_argument("--gamma", type=float, default=0.05, help="quadratic smoothing in the allocation problem")
    a.add_argument("--shortage-cost", type=float, default=4.0)
    a.add_argument("--overage-cost", type=float, default=1.0)
    a.add_argument("--budget", type=float, nargs=2, default=[0.9, 1.3], help="B_t / sum(mu) range")
    a.add_argument("--drift", type=float, default=0.0, help="per-round growth of base demand")
    a.add_argument("--lr", type=float, default=5e-3)
    a.add_argument("--batch-rounds", type=int, default=32)
    a.add_argument("--window", type=int, default=200)
    a.add_argument("--steps-per-round", type=int, default=1)
    a.add_argument("--mse-weight", type=float, default=0.1)
    a.add_argument("--pretrain-rounds", type=int, default=30)
    a.add_argument("--test-rounds", type=int, default=500)
    a.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    a.add_argument("--out", default="results")
    return a.parse_args()


def run_seed(args, seed):
    torch.manual_seed(seed)
    sim = DemandSimulator(
        n_entities=args.n_entities,
        shortage_cost=args.shortage_cost,
        overage_cost=args.overage_cost,
        budget_ratio=tuple(args.budget),
        drift=args.drift,
        seed=seed,
    )
    # Same data stream for every method: history (warm start), online stream, held-out test.
    history = sim.sample_rounds(args.pretrain_rounds, t0=-args.pretrain_rounds)
    stream = sim.sample_rounds(args.T, t0=0)
    test = sim.sample_rounds(args.test_rounds, t0=args.T)
    p, h = sim.p, sim.h

    layer = AllocationLayer(args.n_entities, gamma=args.gamma)
    base = DemandMLP(hidden=tuple(args.hidden), activation=args.activation, init_output=sim.base_level)
    pretrain_mse(base, history, epochs=500)

    res = run_methods(
        base, layer, stream, test, p, h, methods=args.methods, lr=args.lr, steps_per_round=args.steps_per_round,
        batch_rounds=args.batch_rounds, window=args.window, mse_weight=args.mse_weight, seed=seed,
    )
    out = {m: {"online": r["online"], "test": r["test"]} for m, r in res.items()}
    out["_reference"] = {"MSE warm start only": evaluate(lambda b: base(b["x"]), layer, test, p, h)}
    for name, f in reference_predictors(p, h).items():
        out["_reference"][f"plug-in {name}"] = evaluate(f, layer, test, p, h)
    return out


def summarize(runs, methods):
    keys = ["cost", "regret", "pred_mse"]
    rows = {}
    for m in methods:
        rows[LABELS[m]] = {k: np.array([r[m]["test"][k] for r in runs]) for k in keys}
    for name in runs[0]["_reference"]:
        rows[f"[ref] {name}"] = {k: np.array([r["_reference"][name][k] for r in runs]) for k in keys}
    oracle = np.mean([r[methods[0]]["test"]["oracle_cost"] for r in runs])
    lines = [
        f"Held-out test rounds, mean ± std over {len(runs)} seeds. "
        f"Hindsight-optimal cost (demand known) = {oracle:.2f}.",
        "",
        "| predictor | decision cost ↓ | regret ↓ | prediction MSE |",
        "|---|---:|---:|---:|",
    ]
    for name, v in rows.items():
        cells = [f"{v[k].mean():.2f} ± {v[k].std():.2f}" for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(runs, methods, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ends = {}
    for m in methods:
        reg = np.array([r[m]["online"]["regret"] for r in runs])  # (seeds, T)
        running = np.cumsum(reg, axis=1) / np.arange(1, reg.shape[1] + 1)
        mean = running.mean(0)
        t = np.arange(1, len(mean) + 1)
        ax.plot(t, mean, color=COLORS[m], lw=2, label=LABELS[m])
        ends[m] = mean[-1]

    # Direct labels at line ends, nudged apart so they never overlap.
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)
    placed = []
    for m in sorted(ends, key=ends.get):
        y = ends[m] if not placed else max(ends[m], placed[-1] + gap)
        placed.append(y)
        ax.annotate(LABELS[m], xy=(len(mean), ends[m]), xytext=(len(mean) * 1.02, y), color=INK,
                    fontsize=8.5, va="center", annotation_clip=False)

    ax.set_xlabel("online round", color=INK_2)
    ax.set_ylabel("running average regret per round", color=INK_2)
    ax.set_title("Online regret vs. hindsight-optimal allocation (lower is better)", color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args()
    warnings.filterwarnings("ignore")
    torch.set_default_dtype(torch.float64)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in range(args.seeds):
        t0 = time.time()
        runs.append(run_seed(args, seed))
        print(f"seed {seed} done in {time.time() - t0:.0f}s")

    summary = summarize(runs, args.methods)
    fallbacks = {m: sum(r[m]["online"]["solver_fallbacks"] for r in runs) for m in args.methods}
    summary += f"\n\nTraining steps retried with the fallback solver: {fallbacks}"
    print("\n" + summary)
    (out / "summary.md").write_text(f"Settings: `{vars(args)}`\n\n{summary}\n")
    (out / "results.json").write_text(json.dumps({"args": vars(args), "runs": runs}))
    plot(runs, args.methods, out / "online_regret.png")
    print(f"\nwrote {out}/summary.md, {out}/results.json, {out}/online_regret.png")


if __name__ == "__main__":
    main()
