"""Exploratory data analysis: data-quality summary + plots, saved per dataset."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DatasetConfig


def _save(fig, path: Path):
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run_eda(raw: pd.DataFrame, cfg: DatasetConfig, plot_dir: Path, out_dir: Path) -> dict:
    """`raw` is the CSV as read (before cleaning), so quality checks see the real file."""
    plot_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    df = raw.copy()
    ts = pd.to_datetime(df[cfg.timestamp_col], errors="coerce")
    y = df[cfg.target]
    num = df.select_dtypes("number")
    cat_cols = [c for c in df.columns if c not in num.columns and c != cfg.timestamp_col]

    summary = {
        "dataset": cfg.name,
        "rows": int(len(df)), "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_values": {c: int(df[c].nunique()) for c in df.columns},
        "timestamp_min": str(ts.min()), "timestamp_max": str(ts.max()),
        "unparseable_timestamps": int(ts.isna().sum()),
        "unique_timestamps": int(ts.nunique()),
        "interval_counts": {str(k): int(v) for k, v in ts.sort_values().diff().value_counts().head(5).items()},
        "target_describe": {k: float(v) for k, v in y.describe().items()},
        "target_negative_values": int((y < 0).sum()),
        "target_lag1_autocorr": float(y.autocorr(1)),
        "corr_with_target": {c: float(v) for c, v in num.corr()[cfg.target].drop(cfg.target).items()},
        "categorical_counts": {c: {str(k): int(v) for k, v in df[c].value_counts().head(20).items()}
                               for c in cat_cols},
        "target_mean_by_category": {c: {str(k): float(v) for k, v in df.groupby(c)[cfg.target].mean().items()}
                                    for c in cat_cols if df[c].nunique() <= 20},
    }
    # IQR outlier counts
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    summary["iqr_outliers"] = {c: int(((num[c] < q1[c] - 1.5 * iqr[c]) | (num[c] > q3[c] + 1.5 * iqr[c])).sum())
                               for c in num.columns}
    if {"Latitude", "Longitude"} <= set(df.columns):
        summary["distinct_coords_rounded_3dp"] = int(df[["Latitude", "Longitude"]].round(3).drop_duplicates().shape[0])

    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    unit = cfg.unit_short
    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y, bins=50, color="tab:blue", alpha=0.85)
    ax.set_title(f"{cfg.target} distribution"); ax.set_xlabel(unit); ax.set_ylabel("count")
    _save(fig, plot_dir / "eda_speed_distribution.png")

    # 2. Scatter of key numeric drivers vs target
    drivers = [c for c in ["Vehicle_Count", "Road_Occupancy_%", "Volume"] if c in df.columns]
    if drivers:
        fig, axes = plt.subplots(1, len(drivers), figsize=(6 * len(drivers), 4), squeeze=False)
        for ax, c in zip(axes[0], drivers):
            ax.scatter(df[c], y, s=5, alpha=0.35)
            ax.set_xlabel(c); ax.set_ylabel(cfg.target)
            ax.set_title(f"{c} vs speed (r = {df[c].corr(y):.3f})")
            if c == "Volume":
                ax.set_xscale("log")
        _save(fig, plot_dir / "eda_drivers_vs_speed.png")

    # 3. Correlation matrix
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(corr), 0.8 + 0.5 * len(corr)))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Correlation matrix")
    _save(fig, plot_dir / "eda_correlation_matrix.png")

    # 4. Speed over time (+ hourly profile)
    order = ts.argsort()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].plot(ts.iloc[order], y.iloc[order], lw=0.5)
    axes[0].plot(ts.iloc[order], y.iloc[order].rolling(12, min_periods=1).mean(), lw=1.2, label="rolling mean (12)")
    axes[0].set_title("Speed over time"); axes[0].set_ylabel(unit); axes[0].legend()
    prof = y.groupby(ts.dt.hour).agg(["mean", "std"])
    axes[1].errorbar(prof.index, prof["mean"], yerr=prof["std"], fmt="o-", capsize=3)
    axes[1].set_title("Mean speed by hour of day (±1 std)"); axes[1].set_xlabel("hour"); axes[1].set_ylabel(unit)
    _save(fig, plot_dir / "eda_speed_over_time.png")

    # 5. Missing-value summary
    miss = df.isna().sum()
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(miss) + 1))
    ax.barh(miss.index, miss.values, color="tab:red")
    ax.set_title(f"Missing values per column (total = {int(miss.sum())})"); ax.set_xlabel("count")
    _save(fig, plot_dir / "eda_missing_values.png")

    # 6. Categorical effects (box plots)
    small_cats = [c for c in cat_cols if df[c].nunique() <= 10]
    if small_cats:
        fig, axes = plt.subplots(1, len(small_cats), figsize=(5 * len(small_cats), 4), squeeze=False)
        for ax, c in zip(axes[0], small_cats):
            groups = sorted(df[c].dropna().unique())
            ax.boxplot([y[df[c] == g] for g in groups], tick_labels=groups)
            ax.set_title(f"Speed by {c}"); ax.set_ylabel(unit); ax.tick_params(axis="x", rotation=30)
        _save(fig, plot_dir / "eda_speed_by_category.png")

    # 7. Geography
    if {"Latitude", "Longitude"} <= set(df.columns):
        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(df.Longitude, df.Latitude, c=y, s=4, cmap="viridis")
        fig.colorbar(sc, ax=ax, label=cfg.target)
        ax.set_title("Observation coordinates coloured by speed"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        _save(fig, plot_dir / "eda_geography.png")
    return summary
