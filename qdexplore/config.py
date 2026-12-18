"""Config loading shared by ``qd_explore.py`` and the offline scripts.

Experiment YAMLs may set ``extends: <relative path>`` to inherit from a base
config; nested dicts are deep-merged, everything else is overridden.
Relative paths inside configs are resolved against the project root.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # repo root (configs/, data/, lib/)
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config, resolving ``extends:`` chains."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    extends = cfg.pop("extends", None)
    if extends is not None:
        cfg = _deep_merge(load_config((path.parent / extends).resolve()), cfg)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Absolute paths pass through; relative ones are taken from the project root."""
    return Path(p) if os.path.isabs(p) else PROJECT_ROOT / p
