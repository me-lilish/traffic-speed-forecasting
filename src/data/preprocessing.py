"""Cleaning, chronological splitting, window indexing and train-only normalisation.

Key definitions (used everywhere, tested in tests/test_preprocessing.py):

* The raw time axis 0..T-1 is split BEFORE windowing into contiguous blocks
  train = [0, b1), val = [b1, b2), test = [b2, T) with b1 = floor(0.70 T), b2 = floor(0.85 T).
* A window is identified by its *prediction time* t (the last observed step).
  Inputs use steps t-L+1 .. t (L = lookback). Targets are speed at t+h for every horizon h.
* A window belongs to split S = [s0, s1) iff ALL its targets lie in S:
  t + 1 >= s0 and t + max(h) <= s1 - 1. Inputs must exist (t - L + 1 >= 0); val/test
  inputs may reach back into the previous split (that is past data, not leakage).
* Every horizon uses the same set of windows, so horizons are directly comparable.
* Normalisation statistics and per-sensor encodings are fitted on raw TRAIN steps only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from src.data.loading import SPEED


# ----------------------------------------------------------------------------- cleaning
@dataclass
class CleaningReport:
    n_values: int
    speed_nan_before: int
    speed_out_of_range: int
    flow_negative: int
    occupancy_out_of_range: int
    imputed_input_values: int


def clean_tensor(x: np.ndarray, speed_min: float, speed_max: float):
    """Return (x_clean, valid_target_mask, report).

    * Physically invalid values (speed outside [speed_min, speed_max], negative flow,
      occupancy outside [0, 1]) and NaNs are marked invalid.
    * Zero speed is NOT treated as missing (it may be a real stop); it is only invalid if
      it falls outside the configured range.
    * For INPUTS, invalid values are filled by forward-fill along time per sensor (only
      uses the past), falling back to the train-free constant 0 for leading gaps -- no
      future information is used.
    * valid_target_mask (T, N) marks speed values that were valid in the raw data; invalid
      targets are excluded from training and metrics.
    """
    from src.data.loading import CHANNELS

    x = x.astype(np.float32, copy=True)
    sp = x[..., SPEED]
    fl = x[..., CHANNELS.index("flow")]
    oc = x[..., CHANNELS.index("occupancy")]
    nan_before = int(np.isnan(sp).sum())
    bad_sp = np.isnan(sp) | (sp < speed_min) | (sp > speed_max)
    bad_fl = np.isnan(fl) | (fl < 0)
    bad_oc = np.isnan(oc) | (oc < 0) | (oc > 1)
    valid_target = ~bad_sp
    for arr, bad in ((sp, bad_sp), (fl, bad_fl), (oc, bad_oc)):
        arr[bad] = np.nan
    n_imputed = int(np.isnan(x).sum())
    if n_imputed:
        x = forward_fill_time(x)
        x = np.nan_to_num(x, nan=0.0)
    rep = CleaningReport(
        n_values=int(sp.size),
        speed_nan_before=nan_before,
        speed_out_of_range=int(bad_sp.sum()) - nan_before,
        flow_negative=int((fl < 0).sum()),
        occupancy_out_of_range=int(bad_oc.sum()),
        imputed_input_values=n_imputed,
    )
    return x, valid_target, asdict(rep)


def forward_fill_time(x: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs along axis 0 (time), per sensor/channel. Uses past values only."""
    t = x.shape[0]
    mask = np.isnan(x)
    idx = np.where(~mask, np.arange(t).reshape(-1, *([1] * (x.ndim - 1))), 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(x, idx, axis=0)
    return out


# ----------------------------------------------------------------------------- splits
@dataclass
class SplitBoundaries:
    T: int
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]

    def as_dict(self):
        return asdict(self)


def chronological_split(T: int, train: float = 0.7, val: float = 0.15) -> SplitBoundaries:
    if not (0 < train < 1 and 0 < val < 1 and train + val < 1):
        raise ValueError("invalid split fractions")
    b1 = int(np.floor(train * T))
    b2 = int(np.floor((train + val) * T))
    return SplitBoundaries(T=T, train=(0, b1), val=(b1, b2), test=(b2, T))


def window_times(split: tuple[int, int], lookback: int, max_h: int) -> np.ndarray:
    """Prediction times t whose targets t+1..t+max_h all fall inside `split`."""
    s0, s1 = split
    lo = max(s0 - 1, lookback - 1)
    hi = s1 - 1 - max_h  # inclusive
    if hi < lo:
        return np.empty(0, dtype=np.int64)
    return np.arange(lo, hi + 1, dtype=np.int64)


def window_accounting(b: SplitBoundaries, lookback: int, max_h: int) -> dict:
    """Number of prediction times kept per split, and how many raw steps of each split
    cannot serve as a prediction time (boundary discards)."""
    out = {}
    for name in ("train", "val", "test"):
        s0, s1 = getattr(b, name)
        times = window_times((s0, s1), lookback, max_h)
        out[name] = {
            "raw_steps": s1 - s0,
            "prediction_times": int(len(times)),
            "first_t": int(times[0]) if len(times) else None,
            "last_t": int(times[-1]) if len(times) else None,
            "first_target_t": int(times[0] + 1) if len(times) else None,
            "last_target_t": int(times[-1] + max_h) if len(times) else None,
            "discarded_vs_raw_steps": int((s1 - s0) - len(times)),
        }
    return out


# ----------------------------------------------------------------------------- scaling
class ChannelScaler:
    """Per-channel standardisation fitted on TRAIN steps only."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x: np.ndarray, train_range: tuple[int, int]):
        s0, s1 = train_range
        seg = x[s0:s1].reshape(-1, x.shape[-1]).astype(np.float64)
        self.mean_ = seg.mean(axis=0).astype(np.float32)
        self.std_ = (seg.std(axis=0) + 1e-6).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def to_dict(self):
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}


def sensor_encoding(x: np.ndarray, train_range: tuple[int, int]) -> np.ndarray:
    """(N, 2) per-sensor [mean speed, std speed] computed on TRAIN steps only.
    This is a categorical (target-statistics) encoding of sensor identity, used where
    one-hot is impractical (HistGradientBoosting supports <=255 categories, N=307)."""
    s0, s1 = train_range
    sp = x[s0:s1, :, SPEED].astype(np.float64)
    return np.stack([sp.mean(axis=0), sp.std(axis=0)], axis=1).astype(np.float32)
