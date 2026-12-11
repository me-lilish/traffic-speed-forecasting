"""Tabular features for window (t, sensor) pairs, computed on demand in batches.

Every feature uses only steps <= t (the prediction time). Leakage is tested in
tests/test_features.py by perturbing all values after t and checking features are unchanged.

Feature groups (column order is fixed by `feature_names`):
  lags      speed/flow/occupancy at t-L+1..t, standardised with TRAIN-only scaler (3*L)
  summary   mean, std, min of the last L raw speeds; speed change over last 1/3/L-1 steps
  sensor    train-only per-sensor mean and std of speed (categorical encoding of sensor id)
  phase     sin/cos of daily phase (t mod 288) and weekly phase (t mod 2016) -- only the
            5-min period is used, NOT any calendar date (no timestamps are documented)
  spatial   (optional) distance-weighted mean speed of graph neighbours at t, and its
            difference to the sensor's own speed at t

The Ridge model additionally receives a one-hot sensor id (built in src/models/train.py).
"""
from __future__ import annotations

import numpy as np

from src.data.loading import CHANNELS, SPEED

STEPS_PER_DAY = 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY


def feature_names(lookback: int, spatial: bool) -> list[str]:
    names = []
    for c in CHANNELS:
        names += [f"{c}_lag{lookback - 1 - k}" for k in range(lookback)]  # lag0 = time t
    names += ["speed_mean", "speed_std", "speed_min", "speed_d1", "speed_d3", "speed_dL"]
    names += ["sensor_mean_speed", "sensor_std_speed"]
    names += ["day_sin", "day_cos", "week_sin", "week_cos"]
    if spatial:
        names += ["nbr_speed", "nbr_minus_own"]
    return names


def neighbour_weights(edges, n_sensors: int, sigma: float | None = None) -> np.ndarray:
    """Row-normalised (N, N) weight matrix from the edge list (Gaussian kernel on road
    distance in metres; the graph is treated as undirected -- see DATASET_ANALYSIS.md).
    Sensors without neighbours get an all-zero row (feature falls back to own speed)."""
    f = edges["from_id"].to_numpy().astype(int)
    t = edges["to_id"].to_numpy().astype(int)
    d = edges["cost"].to_numpy().astype(float)
    if f.max() >= n_sensors or t.max() >= n_sensors or min(f.min(), t.min()) < 0:
        raise ValueError("edge ids outside sensor index range")
    sigma = sigma or float(np.std(d))
    w = np.exp(-((d / sigma) ** 2))
    W = np.zeros((n_sensors, n_sensors), dtype=np.float64)
    for a, b, ww in zip(f, t, w):
        if a == b:
            continue
        W[a, b] = max(W[a, b], ww)
        W[b, a] = max(W[b, a], ww)
    rs = W.sum(axis=1, keepdims=True)
    W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)
    return W.astype(np.float32)


class FeatureBuilder:
    """Holds references (not copies) to the cleaned tensor and train-fitted statistics."""

    def __init__(self, x_clean: np.ndarray, scaler, sensor_enc: np.ndarray, lookback: int,
                 W: np.ndarray | None = None):
        self.x = x_clean
        self.xs = scaler.transform(x_clean).astype(np.float32)  # one scaled copy
        self.sensor_enc = sensor_enc
        self.L = lookback
        self.W = W
        self.spatial = W is not None
        if self.spatial:
            sp = x_clean[..., SPEED]
            nbr = sp @ W.T  # (T, N): weighted neighbour speed at each step
            has = W.sum(axis=1) > 0
            nbr[:, ~has] = sp[:, ~has]
            self.nbr = nbr.astype(np.float32)
        self.names = feature_names(lookback, self.spatial)

    @property
    def n_features(self) -> int:
        return len(self.names)

    def build(self, t: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Features for paired arrays t (prediction times) and s (sensor ids)."""
        t = np.asarray(t, dtype=np.int64)
        s = np.asarray(s, dtype=np.int64)
        L = self.L
        offs = np.arange(-L + 1, 1)
        tt = t[:, None] + offs[None, :]  # (B, L)
        if tt.min() < 0:
            raise IndexError("window reaches before start of series")
        win = self.xs[tt, s[:, None], :]  # (B, L, C) scaled
        raw_sp = self.x[tt, s[:, None], SPEED]  # (B, L)
        parts = [win[:, :, c] for c in range(len(CHANNELS))]
        parts.append(np.stack([
            raw_sp.mean(1), raw_sp.std(1), raw_sp.min(1),
            raw_sp[:, -1] - raw_sp[:, -2], raw_sp[:, -1] - raw_sp[:, -4],
            raw_sp[:, -1] - raw_sp[:, 0],
        ], axis=1))
        parts.append(self.sensor_enc[s])
        dphi = 2 * np.pi * (t % STEPS_PER_DAY) / STEPS_PER_DAY
        wphi = 2 * np.pi * (t % STEPS_PER_WEEK) / STEPS_PER_WEEK
        parts.append(np.stack([np.sin(dphi), np.cos(dphi), np.sin(wphi), np.cos(wphi)], 1))
        if self.spatial:
            nb = self.nbr[t, s]
            parts.append(np.stack([nb, nb - raw_sp[:, -1]], axis=1))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def last_speed(self, t, s) -> np.ndarray:
        return self.x[np.asarray(t), np.asarray(s), SPEED]

    def sequence(self, t, s) -> np.ndarray:
        """(B, L, C) scaled input sequence for the recurrent model."""
        t = np.asarray(t, dtype=np.int64)
        tt = t[:, None] + np.arange(-self.L + 1, 1)[None, :]
        return self.xs[tt, np.asarray(s)[:, None], :]


def window_index(times: np.ndarray, n_sensors: int) -> tuple[np.ndarray, np.ndarray]:
    """All (t, s) pairs for given prediction times, time-major order."""
    t = np.repeat(times, n_sensors)
    s = np.tile(np.arange(n_sensors), len(times))
    return t, s


def targets(x_clean: np.ndarray, valid: np.ndarray, t, s, horizons) -> tuple[np.ndarray, np.ndarray]:
    """(B, H) future speed targets and validity mask. Targets are ONLY used as labels."""
    t = np.asarray(t)
    s = np.asarray(s)
    y = np.stack([x_clean[t + h, s, SPEED] for h in horizons], axis=1)
    m = np.stack([valid[t + h, s] for h in horizons], axis=1)
    return y.astype(np.float32), m
