"""Zero-shot transfer test: apply the models TRAINED ON PEMS04 to PEMS08 (a different PeMS
network: 170 sensors, 62 days) without any retraining.

Protocol (no PEMS08 test information is used for anything but scoring):
* PEMS08 is split 70/15/15 on its own time axis, exactly like PEMS04; only its TEST windows
  (last 15 %) are scored.
* Input scaling: the PEMS04 training scaler (that is what the models were trained with).
* Sensor identity: PEMS08 sensors are unknown to the models, so
  - HGB's sensor encoding (mean/std speed) is computed from PEMS08's TRAIN part only;
  - the GRU gets the mean of its 307 PEMS04 sensor embeddings for every PEMS08 sensor;
  - Ridge gets the mean of its 307 one-hot sensor weights.
* Spatial HGB uses PEMS08's own graph (same Gaussian-kernel recipe).
* Cycle features: both files start at step 0; their real start times/weekdays are not
  documented, so the daily/weekly phase may be misaligned between the two networks.

Run:  .venv\\Scripts\\python.exe -m src.tools.transfer_pems08
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from src.data.loading import series_to_tensor
from src.data.preprocessing import (chronological_split, clean_tensor, sensor_encoding,
                                    window_times)
from src.features.build_features import FeatureBuilder, neighbour_weights, targets, window_index
from src.models.evaluate import condition_breakdown, metrics_table
from src.utils.config import PROJECT_ROOT, load_config
from src.utils.reproducibility import set_seed

LABEL = "TRANSFER PEMS04->PEMS08 (zero-shot, test split of PEMS08)"


def adapt_models(models: dict, n_new: int) -> dict:
    out = {}
    for name, m in models.items():
        if name == "ridge":
            r = copy.deepcopy(m)
            r.sensor_w_ = np.repeat(m.sensor_w_.mean(0, keepdims=True), n_new, axis=0)
            r.N = n_new
            out[name] = r
        elif name == "gru":
            import torch

            g = copy.deepcopy(m)
            mean_emb = m.net.emb.weight.data.mean(0, keepdim=True)
            g.net.emb = torch.nn.Embedding(n_new, mean_emb.shape[1])
            g.net.emb.weight.data[:] = mean_emb.repeat(n_new, 1)
            g.N = n_new
            out[name] = g
        else:  # hgb variants use the (re-computed) sensor encoding features
            out[name] = m
    return out


def main():
    from run_pipeline import load_models, load_prepared, predict_all

    cfg = load_config()
    set_seed(cfg["seed"])
    _, _, pre, meta04 = load_prepared(cfg)
    df = pd.read_parquet(PROJECT_ROOT / "data/raw/PEMS08/PEMS08_series.parquet")
    edges = pd.read_parquet(PROJECT_ROOT / "data/raw/PEMS08/PEMS08_edges.parquet")
    x = series_to_tensor(df)
    T, N, _ = x.shape
    cl = cfg["cleaning"]
    x, valid, crep = clean_tensor(x, cl["speed_min"], cl["speed_max"])
    b = chronological_split(T, cfg["split"]["train"], cfg["split"]["val"])
    L, H = meta04["lookback"], meta04["horizons"]
    enc = sensor_encoding(x, b.train)
    W = neighbour_weights(edges, N)
    fb = FeatureBuilder(x, pre["scaler"], enc, L, W)
    times = window_times(b.test, L, max(H))
    t, s = window_index(times, N)
    models = adapt_models(load_models(cfg, meta04["N"]), N)
    preds = predict_all(models, fb, x, t, s, H, cfg["features"]["moving_average_window"])
    y, m = targets(x, valid, t, s, H)
    tab = metrics_table(y, m, preds, H, cfg["cleaning"]["mape_min_actual"], "pems08_test")
    tab["label"] = LABEL
    mets = PROJECT_ROOT / cfg["paths"]["metrics"]
    tab.to_csv(mets / "transfer_pems08_test_metrics.csv", index=False)
    cond = condition_breakdown(y, m, preds, fb.last_speed(t, s), H, cfg["cleaning"]["congestion_speed"])
    cond.to_csv(mets / "transfer_pems08_condition_breakdown.csv", index=False)
    info = {"label": LABEL, "T": T, "N": N, "boundaries": b.as_dict(),
            "test_prediction_times": int(len(times)), "test_windows": int(len(t)),
            "cleaning": crep, "flow_max": float(x[..., 1].max()),
            "pems04_flow_max_train_range": 919.0}
    (mets / "transfer_pems08_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    pv = tab.pivot(index="model", columns="minutes", values="MAE").round(3)
    pc = tab.pivot(index="model", columns="minutes", values="MAE_vs_persistence_pct").round(1)
    r2 = tab.pivot(index="model", columns="minutes", values="R2").round(3)
    print(LABEL, json.dumps(info))
    print("MAE\n", pv.to_string(), "\n\nvs persistence %\n", pc.to_string(), "\n\nR2\n", r2.to_string())


if __name__ == "__main__":
    main()
