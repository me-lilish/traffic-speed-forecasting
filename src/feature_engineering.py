"""Row-wise (stateless) feature engineering, shared by training and inference.

Nothing here looks at other rows or at the target, so it is safe to apply before
splitting and cannot leak information across the train/validation/test boundary.
"""
import numpy as np
import pandas as pd

from .config import DatasetConfig

TIME_FEATURES = [
    "hour", "day_of_week", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def add_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.day_of_week
    out["hour"] = hour
    out["day_of_week"] = dow
    out["is_weekend"] = (dow >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    if "Volume" in out.columns:  # heavy right tail (15 .. 9,386) -> log helps linear models
        vol = pd.to_numeric(out["Volume"], errors="coerce")  # missing -> NaN -> imputed later
        out["log_volume"] = np.log1p(vol.clip(lower=0))
    return out


def feature_lists(cfg: DatasetConfig, df_with_features: pd.DataFrame):
    numeric = list(cfg.numeric_features) + TIME_FEATURES
    if "log_volume" in df_with_features.columns and "Volume" in cfg.numeric_features:
        numeric.append("log_volume")
    return numeric, list(cfg.categorical_features)
