from __future__ import annotations

import copy
import importlib
from pathlib import Path

import yaml


def import_object(path: str):
    """Import "package.module:Name" (user-defined problems, models, simulators, losses)."""
    if ":" not in path:
        raise ValueError(f"{path!r} is not a registered name and not an import path like 'my_module:MyClass'")
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} must look like key.subkey=value")
        set_nested(cfg, key, yaml.safe_load(raw))
    return cfg


def set_nested(cfg: dict, dotted: str, value):
    node = cfg
    *parents, last = dotted.split(".")
    for k in parents:
        node = node.setdefault(k, {})
    node[last] = value


def merged(base: dict, extra: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
