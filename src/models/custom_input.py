"""Forecast from a user-supplied 1-hour window (dashboard page "Your Own Data").

The user gives 12 consecutive 5-min readings of speed (mph), flow (vehicles / 5 min, all
lanes) and occupancy (fraction 0-1) for ONE sensor, chooses which PEMS04 sensor it is
(sensor identity is a categorical model input) and the position in the daily / weekly
cycle of the last reading.

To guarantee exactly the same features as in training, the window is placed into a small
blank tensor at a virtual time index t with the requested cycle position and passed through
the SAME FeatureBuilder (without the spatial block). Models that need neighbouring sensors'
speeds (Ridge and spatial HGB) cannot be used with a single-sensor input and are skipped;
`hgb_nospatial`, the GRU and the two baselines are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np

from src.data.loading import CHANNELS
from src.features.build_features import STEPS_PER_DAY, STEPS_PER_WEEK, FeatureBuilder
from src.models.baselines import MovingAverageBaseline, PersistenceBaseline
from src.utils.config import PROJECT_ROOT

USABLE_MODELS = ("persistence", "moving_average", "hgb_nospatial", "gru")
SKIPPED_MODELS = {"ridge": "needs neighbouring sensors' speeds (spatial feature)",
                  "hgb": "needs neighbouring sensors' speeds (spatial feature)"}
# plausible ranges (from the PEMS04 inspection) for input validation
LIMITS = {"speed": (0.0, 100.0), "flow": (0.0, 2000.0), "occupancy": (0.0, 1.0)}
TRAIN_RANGE = {"speed": (3.0, 85.2), "flow": (0.0, 919.0), "occupancy": (0.0, 0.7716)}


@dataclass
class CustomArtifacts:
    scaler: object
    sensor_enc: np.ndarray
    lookback: int
    horizons: list
    n_sensors: int
    models: dict


def load_custom_artifacts(cfg) -> CustomArtifacts:
    from src.models.train import GRUForecaster, load_sklearn, torch_available

    proc = PROJECT_ROOT / cfg["paths"]["processed"]
    mdir = PROJECT_ROOT / cfg["paths"]["models"]
    pre = joblib.load(proc / "preprocess.joblib")
    models = {}
    if (mdir / "hgb_nospatial.joblib").exists():
        models["hgb_nospatial"] = load_sklearn(mdir / "hgb_nospatial.joblib")
    if (mdir / "gru.pt").exists() and torch_available():
        models["gru"] = GRUForecaster.load(mdir / "gru.pt")
    return CustomArtifacts(pre["scaler"], pre["sensor_enc"], pre["lookback"],
                           list(pre["horizons"]), int(pre["sensor_enc"].shape[0]), models)


def virtual_time(day_in_cycle: int, step_in_day: int, lookback: int = 12) -> int:
    """Smallest index t >= lookback-1 with t mod 288 == step and (t // 288) mod 7 == day."""
    if not (0 <= day_in_cycle < 7 and 0 <= step_in_day < STEPS_PER_DAY):
        raise ValueError("day must be 0-6 and step 0-287")
    t = day_in_cycle * STEPS_PER_DAY + step_in_day
    if t < lookback - 1:
        t += STEPS_PER_WEEK
    return t


def validate_window(window: np.ndarray) -> list[str]:
    """Return a list of problems (empty = OK). window: (12, 3) in CHANNELS order."""
    probs = []
    w = np.asarray(window, dtype=float)
    if w.shape != (12, 3):
        return [f"expected 12 rows x 3 columns (speed, flow, occupancy), got {w.shape}"]
    if not np.isfinite(w).all():
        probs.append("all 36 values must be numbers")
        return probs
    for i, c in enumerate(CHANNELS):
        lo, hi = LIMITS[c]
        if (w[:, i] < lo).any() or (w[:, i] > hi).any():
            probs.append(f"{c} must be between {lo} and {hi}")
    return probs


def out_of_training_range(window: np.ndarray) -> list[str]:
    w = np.asarray(window, dtype=float)
    notes = []
    for i, c in enumerate(CHANNELS):
        lo, hi = TRAIN_RANGE[c]
        if (w[:, i] < lo).any() or (w[:, i] > hi).any():
            notes.append(f"{c} outside the range seen in PEMS04 ({lo} - {hi}); "
                         "predictions are extrapolations")
    return notes


def forecast_from_window(art: CustomArtifacts, window: np.ndarray, sensor: int,
                         day_in_cycle: int, step_in_day: int) -> dict[str, np.ndarray]:
    """Predicted speed (mph) at the configured horizons for each usable model."""
    probs = validate_window(window)
    if probs:
        raise ValueError("; ".join(probs))
    if not 0 <= sensor < art.n_sensors:
        raise ValueError(f"sensor must be 0-{art.n_sensors - 1}")
    L = art.lookback
    t = virtual_time(day_in_cycle, step_in_day, L)
    x = np.zeros((t + 1, art.n_sensors, len(CHANNELS)), dtype=np.float32)
    x[t - L + 1: t + 1, sensor, :] = np.asarray(window, dtype=np.float32)
    fb = FeatureBuilder(x, art.scaler, art.sensor_enc, L, W=None)
    tt, ss = np.array([t]), np.array([sensor])
    H = art.horizons
    out = {
        "persistence": PersistenceBaseline().predict(x, tt, ss, H)[0],
        "moving_average": MovingAverageBaseline(L).predict(x, tt, ss, H)[0],
    }
    X = fb.build(tt, ss)
    last = fb.last_speed(tt, ss)
    if "hgb_nospatial" in art.models:
        m = art.models["hgb_nospatial"]
        out["hgb_nospatial"] = m.predict(X[:, m.feature_cols], last)[0]
    if "gru" in art.models:
        out["gru"] = art.models["gru"].predict(fb, tt, ss)[0]
    return out
