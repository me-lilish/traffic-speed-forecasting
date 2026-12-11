"""Candidate models, validation-based selection, and TimeSeriesSplit cross-validation."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .config import SEED
from .evaluate import regression_metrics
from .preprocessing import build_preprocessor


def candidate_models(numeric: list, categorical: list) -> dict:
    """Small, defensible set: baseline -> linear -> two tree ensembles."""
    def pipe(model, scale):
        return Pipeline([("prep", build_preprocessor(numeric, categorical, scale)), ("model", model)])

    return {
        "Dummy (mean)": pipe(DummyRegressor(strategy="mean"), scale=False),
        "Ridge": pipe(Ridge(alpha=1.0), scale=True),
        "RandomForest": pipe(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED), scale=False),
        "HistGradientBoosting": pipe(HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=SEED), scale=False),
    }


def compare_on_validation(models: dict, X_tr, y_tr, X_va, y_va) -> pd.DataFrame:
    rows = []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        rows.append({"model": name, "split": "validation", **regression_metrics(y_va, m.predict(X_va))})
        rows.append({"model": name, "split": "train", **regression_metrics(y_tr, m.predict(X_tr))})
    return pd.DataFrame(rows)


def time_series_cv(models: dict, X, y, n_splits: int = 5) -> pd.DataFrame:
    """Expanding-window CV on train+val only (test set never touched)."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for name, m in models.items():
        maes = []
        for tr_idx, va_idx in tscv.split(X):
            mm = clone(m).fit(X.iloc[tr_idx], y.iloc[tr_idx])
            maes.append(regression_metrics(y.iloc[va_idx], mm.predict(X.iloc[va_idx]))["MAE"])
        rows.append({"model": name, "cv_MAE_mean": np.mean(maes), "cv_MAE_std": np.std(maes)})
    return pd.DataFrame(rows)
