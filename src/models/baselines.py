"""Non-learned baselines. Both use only observed speeds up to the prediction time t."""
from __future__ import annotations

import numpy as np

from src.data.loading import SPEED


class PersistenceBaseline:
    """speed(t + h) := speed(t) for every horizon h."""

    name = "persistence"

    def predict(self, x_clean: np.ndarray, t, s, horizons) -> np.ndarray:
        last = x_clean[np.asarray(t), np.asarray(s), SPEED]
        return np.repeat(last[:, None], len(horizons), axis=1).astype(np.float32)


class MovingAverageBaseline:
    """speed(t + h) := mean(speed(t-w+1 .. t)) for every horizon h."""

    name = "moving_average"

    def __init__(self, window: int = 12):
        self.window = window

    def predict(self, x_clean: np.ndarray, t, s, horizons) -> np.ndarray:
        t = np.asarray(t)
        s = np.asarray(s)
        tt = t[:, None] + np.arange(-self.window + 1, 1)[None, :]
        if tt.min() < 0:
            raise IndexError("moving-average window reaches before series start")
        m = x_clean[tt, s[:, None], SPEED].mean(axis=1)
        return np.repeat(m[:, None], len(horizons), axis=1).astype(np.float32)
