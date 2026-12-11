"""Metrics and error breakdowns.

MAPE strategy: computed only on points with |actual| >= `mape_min_actual` mph (default 5);
the number of excluded points is reported. WAPE = sum|e| / sum|y| over all valid points,
which is well-defined even when individual actuals are ~0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y: np.ndarray, p: np.ndarray, mape_min_actual: float = 5.0) -> dict:
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError("shape mismatch")
    n = len(y)
    if n == 0:
        return {"n": 0, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "MAPE": np.nan,
                "WAPE": np.nan, "mape_excluded": 0}
    e = p - y
    mae = float(np.mean(np.abs(e)))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else np.nan
    keep = np.abs(y) >= mape_min_actual
    mape = float(np.mean(np.abs(e[keep]) / np.abs(y[keep])) * 100) if keep.any() else np.nan
    denom = float(np.sum(np.abs(y)))
    wape = float(np.sum(np.abs(e)) / denom * 100) if denom > 0 else np.nan
    return {"n": int(n), "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape, "WAPE": wape,
            "mape_excluded": int((~keep).sum())}


def metrics_table(y: np.ndarray, mask: np.ndarray, preds: dict[str, np.ndarray],
                  horizons, mape_min_actual: float, split: str) -> pd.DataFrame:
    """y, mask, preds[model]: (B, H). Returns long table model x horizon."""
    rows = []
    for name, p in preds.items():
        for j, h in enumerate(horizons):
            m = mask[:, j]
            r = regression_metrics(y[m, j], p[m, j], mape_min_actual)
            rows.append({"split": split, "model": name, "horizon": h, "minutes": 5 * h, **r})
    df = pd.DataFrame(rows)
    base = df[df.model == "persistence"].set_index("horizon")["MAE"]
    df["MAE_vs_persistence_pct"] = [
        100 * (r.MAE - base.get(r.horizon, np.nan)) / base.get(r.horizon, np.nan)
        for r in df.itertuples()
    ]
    return df


def per_sensor_mae(y, mask, p, s, n_sensors) -> np.ndarray:
    """(N, H) MAE per sensor and horizon."""
    out = np.full((n_sensors, y.shape[1]), np.nan)
    for j in range(y.shape[1]):
        m = mask[:, j]
        err = np.abs(p[m, j] - y[m, j])
        ss = s[m]
        sums = np.bincount(ss, weights=err, minlength=n_sensors)
        cnt = np.bincount(ss, minlength=n_sensors)
        out[:, j] = np.divide(sums, cnt, out=np.full(n_sensors, np.nan), where=cnt > 0)
    return out


def condition_labels(last_speed: np.ndarray, y_h: np.ndarray, congestion: float,
                     change: float = 10.0) -> np.ndarray:
    """Traffic condition of a window for error breakdowns (analysis only, never a feature):
    'congested'  speed at t < congestion threshold
    'free-flow'  speed at t >= threshold
    plus 'transition' if |y(t+h) - speed(t)| >= change mph (uses the future label, so this
    grouping is strictly diagnostic)."""
    lab = np.where(last_speed < congestion, "congested", "free-flow").astype(object)
    lab[np.abs(y_h - last_speed) >= change] = "transition"
    return lab


def condition_breakdown(y, mask, preds: dict, last_speed, horizons, congestion) -> pd.DataFrame:
    rows = []
    for j, h in enumerate(horizons):
        m = mask[:, j]
        lab = condition_labels(last_speed[m], y[m, j], congestion)
        for cond in ("free-flow", "congested", "transition"):
            k = lab == cond
            for name, p in preds.items():
                r = regression_metrics(y[m, j][k], p[m, j][k])
                rows.append({"horizon": h, "condition": cond, "model": name,
                             "n": r["n"], "MAE": r["MAE"], "RMSE": r["RMSE"]})
    return pd.DataFrame(rows)
