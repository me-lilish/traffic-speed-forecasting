"""Inference: load a saved model bundle and predict speed for new records.

CLI usage:
    python -m src.predict --dataset B --timestamp "2024-05-29 08:30" --Volume 1200
    python -m src.predict --dataset A --timestamp "2024-03-20 17:00" --Vehicle_Count 250 \
        --Road_Occupancy_% 85 --Traffic_Light_State Red --Weather_Condition Rain
"""
import argparse
import json

import joblib
import pandas as pd

from .config import DATASETS, MODELS
from .feature_engineering import add_features


def model_path(dataset_key: str):
    return MODELS / f"speed_model_{dataset_key}.joblib"


def load_bundle(dataset_key: str) -> dict:
    p = model_path(dataset_key)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run `python run_pipeline.py` first.")
    return joblib.load(p)


def predict_speed(records, bundle: dict) -> list:
    """records: dict or list of dicts with the raw input columns + timestamp.
    Missing numeric inputs are imputed (training median) by the pipeline."""
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records)
    ts_col = bundle["timestamp_col"]
    if ts_col not in df.columns:
        raise ValueError(f"'{ts_col}' is required")
    for c in bundle["raw_inputs"]:
        if c not in df.columns:
            df[c] = None
    for c in bundle["numeric_ranges"]:  # numeric inputs: blanks/None -> NaN (imputed by pipeline)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = add_features(df, ts_col)
    X = df[bundle["features"]]
    return [float(v) for v in bundle["pipeline"].predict(X)]


def main():
    ap = argparse.ArgumentParser(description="Predict traffic speed with a trained model")
    ap.add_argument("--dataset", default="B", choices=list(DATASETS))
    ap.add_argument("--timestamp", required=True)
    args, rest = ap.parse_known_args()
    bundle = load_bundle(args.dataset)
    rec = {bundle["timestamp_col"]: args.timestamp}
    it = iter(rest)
    for k in it:
        name = k.lstrip("-")
        val = next(it)
        try:
            val = float(val)
        except ValueError:
            pass
        rec[name] = val
    unknown = set(rec) - set(bundle["raw_inputs"]) - {bundle["timestamp_col"]}
    if unknown:
        raise SystemExit(f"Unknown inputs {unknown}. Expected: {bundle['raw_inputs']}")
    pred = predict_speed(rec, bundle)[0]
    print(json.dumps({"input": rec, "model": bundle["model_name"],
                      "predicted_speed": round(pred, 2), "unit": bundle["unit"],
                      "note": "model estimate, not a real-time road measurement"}, indent=2))


if __name__ == "__main__":
    main()
