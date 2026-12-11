"""Post-run verification checklist.  Run after `python run_pipeline.py`:

    python tests/verify.py

Exits non-zero on the first failed check.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import DATASETS, METRICS, PLOTS, PREDS, REPORTS
from src.data_loader import load_dataset
from src.feature_engineering import add_features, feature_lists
from src.preprocessing import chronological_split
from src.predict import load_bundle, predict_speed

ok = 0


def check(cond, msg):
    global ok
    if not cond:
        print(f"FAIL: {msg}"); sys.exit(1)
    ok += 1
    print(f"ok  - {msg}")


for key, cfg in DATASETS.items():
    df = load_dataset(cfg)
    check(len(df) > 0, f"[{key}] CSV loads ({len(df)} rows)")
    check(cfg.target in df and pd.api.types.is_numeric_dtype(df[cfg.target]), f"[{key}] target {cfg.target} exists and is numeric")
    fdf = add_features(df, cfg.timestamp_col)
    num, cat = feature_lists(cfg, fdf)
    feats = num + cat
    check(cfg.target not in feats and not set(feats) & set(cfg.excluded), f"[{key}] no target/leaky columns in features")

    tr, va, te = chronological_split(fdf, cfg.timestamp_col)
    check(tr[cfg.timestamp_col].max() < va[cfg.timestamp_col].min() and va[cfg.timestamp_col].max() < te[cfg.timestamp_col].min(),
          f"[{key}] split is strictly chronological with no shared timestamps")
    check(len(tr) + len(va) + len(te) == len(fdf), f"[{key}] split covers every row exactly once")

    b = load_bundle(key)
    check(b["features"] == feats, f"[{key}] saved model features == pipeline features")
    preds = np.array(b["pipeline"].predict(te[feats]))
    saved = pd.read_csv(PREDS / key / "test_predictions.csv")
    check(np.allclose(preds, saved.predicted_speed), f"[{key}] reloaded model reproduces saved test predictions")
    check(np.isfinite(preds).all(), f"[{key}] predictions are finite numbers")
    lo, hi = df[cfg.target].min(), df[cfg.target].max()
    check(((preds >= lo - 1) & (preds <= hi + 1)).all(), f"[{key}] predictions within observed target range [{lo:.1f}, {hi:.1f}]")

    # Metrics in json recomputed from saved predictions
    tm = json.loads((METRICS / key / "test_metrics.json").read_text())
    mae = np.mean(np.abs(saved.actual_speed - saved.predicted_speed))
    check(abs(mae - tm["selected"]["MAE"]) < 1e-9, f"[{key}] stored test MAE matches recomputation ({mae:.4f})")

    # Inference on a brand-new record, incl. an unseen category + missing values
    rec = {cfg.timestamp_col: "2030-01-01 08:00"}
    for c in cfg.categorical_features:
        rec[c] = "NEVER_SEEN"
    p = predict_speed(rec, b)
    check(len(p) == 1 and np.isfinite(p[0]), f"[{key}] inference on new record w/ unseen category + missing values -> {p[0]:.2f}")

    for f in ["eda_summary.json", "model_comparison.csv", "test_metrics.json", "permutation_importance.csv"]:
        check((METRICS / key / f).exists(), f"[{key}] output {f} exists")
    for f in ["actual_vs_predicted.png", "residuals.png", "model_comparison.png", "eda_speed_distribution.png",
              "eda_correlation_matrix.png", "eda_speed_over_time.png", "eda_missing_values.png"]:
        check((PLOTS / key / f).exists(), f"[{key}] plot {f} exists")

check((REPORTS / "pipeline_summary.md").exists(), "pipeline summary report exists")
print(f"\nALL {ok} CHECKS PASSED")
