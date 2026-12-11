"""Configuration loading and path resolution."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None, quick_dev: bool = False) -> dict[str, Any]:
    """Load the YAML config. In quick-dev mode, output paths get a `_quickdev` suffix
    so quick results can never overwrite or be mistaken for final results."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = copy.deepcopy(cfg)
    cfg["quick_dev_mode"] = bool(quick_dev)
    if quick_dev:
        for key in ("processed", "models", "figures", "metrics", "predictions"):
            cfg["paths"][key] = cfg["paths"][key] + "_quickdev"
        q = cfg["quick_dev"]
        cfg["models"]["hgb"]["max_iter"] = q["hgb_max_iter"]
        cfg["models"]["hgb"]["train_sample"] = q["hgb_train_sample"]
        cfg["models"]["gru"]["epochs"] = q["gru_epochs"]
    return cfg


def resolve(cfg: dict[str, Any], key: str) -> Path:
    """Absolute path for cfg['paths'][key], created if missing."""
    p = PROJECT_ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_label(cfg: dict[str, Any]) -> str:
    return "QUICK-DEV (not final)" if cfg.get("quick_dev_mode") else "FINAL"
