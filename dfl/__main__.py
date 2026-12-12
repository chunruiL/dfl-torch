"""python -m dfl CONFIG.yaml [--set key.subkey=value ...] [--output DIR]"""

from __future__ import annotations

import argparse
import sys

from .experiment import run_experiment
from .utils import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dfl", description="Compare decision-focused and MSE training.")
    ap.add_argument("config", help="YAML config file")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set training.epochs=5 --set seeds=[0,1]")
    ap.add_argument("--output", help="output directory (overrides the config's output)")
    args = ap.parse_args(argv)
    sys.path.insert(0, ".")  # so configs can reference modules in the working directory
    cfg = load_config(args.config, args.set)
    if args.output:
        cfg["output"] = args.output
    run_experiment(cfg)


if __name__ == "__main__":
    main()
