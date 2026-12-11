"""Metrics and evaluation plots."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import SEED


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }
    # MAPE is only meaningful when the target is bounded away from zero.
    if np.min(np.abs(y_true)) >= 1.0:
        out["MAPE_%"] = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return out


def plot_actual_vs_pred(y, p, title, path: Path, unit: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, p, s=10, alpha=0.5)
    lo, hi = min(np.min(y), np.min(p)), max(np.max(y), np.max(p))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect prediction")
    ax.set_xlabel(f"Actual speed ({unit})"); ax.set_ylabel(f"Predicted speed ({unit})")
    ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_residuals(y, p, title, path: Path, unit: str):
    r = np.asarray(y) - np.asarray(p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(r, bins=40, color="tab:purple", alpha=0.8)
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_title("Error distribution (actual - predicted)"); axes[0].set_xlabel(unit)
    axes[1].scatter(p, r, s=8, alpha=0.5)
    axes[1].axhline(0, color="r", lw=1)
    axes[1].set_title("Residuals vs predicted"); axes[1].set_xlabel(f"Predicted ({unit})")
    axes[1].set_ylabel("Residual")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_test_timeline(ts, y, p, title, path: Path, unit: str):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ts, y, lw=0.8, label="actual")
    ax.plot(ts, p, lw=0.8, label="predicted")
    ax.set_ylabel(unit); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, path: Path):
    v = df[df.split == "validation"].set_index("model")
    fig, ax = plt.subplots(figsize=(7, 4))
    v["MAE"].plot.barh(ax=ax, color="tab:blue")
    ax.set_xlabel("Validation MAE (lower is better)"); ax.set_title("Model comparison")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def permutation_importance_table(model, X, y, n_repeats=10) -> pd.DataFrame:
    res = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=SEED,
                                 scoring="neg_mean_absolute_error", n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "MAE_increase_mean": res.importances_mean,
                          "MAE_increase_std": res.importances_std})
            .sort_values("MAE_increase_mean", ascending=False).reset_index(drop=True))


def plot_importance(imp: pd.DataFrame, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(imp))))
    d = imp.iloc[::-1]
    ax.barh(d.feature, d.MAE_increase_mean, xerr=d.MAE_increase_std, color="tab:green")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Increase in test MAE when feature is shuffled"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
