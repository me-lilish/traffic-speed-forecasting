import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def synthetic_tensor():
    """(T=400, N=5, C=3) tensor in project channel order (speed, flow, occupancy)."""
    rng = np.random.default_rng(0)
    T, N = 400, 5
    t = np.arange(T)[:, None]
    speed = 60 + 5 * np.sin(2 * np.pi * t / 288) + rng.normal(0, 1, (T, N))
    flow = 200 + 50 * np.cos(2 * np.pi * t / 288) + rng.normal(0, 5, (T, N))
    occ = np.clip(0.05 + 0.02 * np.sin(2 * np.pi * t / 288) + rng.normal(0, 0.005, (T, N)), 0, 1)
    return np.stack([speed, flow, occ], axis=-1).astype(np.float32)


def raw_available() -> bool:
    return (ROOT / "data/raw/PEMS04/PEMS04_series.parquet").exists()


def processed_available() -> bool:
    return (ROOT / "data/processed/prep_meta.json").exists()
