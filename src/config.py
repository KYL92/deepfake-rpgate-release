"""YAML config loading with single inheritance (`inherit:`) and deep-merge overrides."""
from __future__ import annotations

import copy
import os

import yaml


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, root: str | None = None) -> dict:
    root = root or os.getcwd()
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(parent if os.path.isabs(parent) else os.path.join(root, parent), root)
        cfg = deep_merge(base, cfg)
    return cfg


def load_configs(paths: list[str], overrides: list[str] | None = None) -> dict:
    """Merge several config files left-to-right (e.g. conditions/C12.yaml + smoke.yaml) then `a.b=c` overrides."""
    cfg: dict = {}
    for p in paths:
        cfg = deep_merge(cfg, load_config(p))
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    return cfg
