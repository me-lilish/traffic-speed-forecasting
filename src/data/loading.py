"""Read the raw parquet files into a (T, N, C) float32 tensor with NAMED channels.

Channels are selected by column NAME (as documented on the dataset card and verified in
inspection), never by position. The canonical channel order inside this project is
CHANNELS = ("speed", "flow", "occupancy"); speed is index 0 everywhere downstream.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config

CHANNELS = ("speed", "flow", "occupancy")
SPEED = CHANNELS.index("speed")


def raw_paths(cfg: dict) -> dict[str, Path]:
    raw = PROJECT_ROOT / cfg["paths"]["raw"]
    out = {}
    for rel in list(cfg["dataset"]["files"]) + list(cfg["dataset"].get("optional_files", [])):
        name = Path(rel).name
        key = name.replace(cfg["dataset"]["subset"] + "_", "").replace(".parquet", "")
        out[key] = raw / rel
    return out


def series_to_tensor(df: pd.DataFrame, channels=CHANNELS) -> np.ndarray:
    """Convert a series frame (one row per step, list-valued channel columns) to (T, N, C)."""
    missing = [c for c in channels if c not in df.columns]
    if missing:
        raise KeyError(f"Series parquet lacks channel columns {missing}; has {list(df.columns)}")
    arrs = []
    for c in channels:
        a = np.stack(df[c].to_numpy()).astype(np.float32)  # (T, N)
        arrs.append(a)
    return np.stack(arrs, axis=-1)


def load_series(cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    df = pd.read_parquet(raw_paths(cfg)["series"])
    return series_to_tensor(df)


def load_edges(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_parquet(raw_paths(cfg)["edges"])


def load_sensors(cfg: dict | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    p = raw_paths(cfg).get("sensors")
    if p is None or not p.exists():
        return None
    return pd.read_parquet(p)
