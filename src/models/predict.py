"""Inference from saved artifacts (no retraining).

Recomputes historical-benchmark predictions for arbitrary (prediction time t, sensor) pairs
from the saved processed tensor + saved models. Used by tests to prove that the saved test
predictions shown in the dashboard are exactly what the saved models produce.

CLI:  .venv\\Scripts\\python.exe -m src.models.predict --sensor 10 --t 15000 [--quick-dev]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from src.features.build_features import FeatureBuilder


class Predictor:
    def __init__(self, cfg):
        from run_pipeline import load_models, load_prepared

        self.cfg = cfg
        self.x_clean, self.valid, self.pre, self.meta = load_prepared(cfg)
        self.H = self.meta["horizons"]
        self.fb = FeatureBuilder(self.x_clean, self.pre["scaler"], self.pre["sensor_enc"],
                                 self.meta["lookback"], self.pre["W"])
        self.models = load_models(cfg, self.meta["N"])

    def predict(self, t, s) -> dict[str, np.ndarray]:
        from run_pipeline import predict_all

        t = np.atleast_1d(np.asarray(t, dtype=np.int64))
        s = np.atleast_1d(np.asarray(s, dtype=np.int64))
        if t.min() < self.meta["lookback"] - 1:
            raise ValueError("not enough history before t")
        return predict_all(self.models, self.fb, self.x_clean, t, s, self.H,
                           self.cfg["features"]["moving_average_window"])


def main():
    from src.utils.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", type=int, required=True)
    ap.add_argument("--t", type=int, required=True, help="prediction time index (last observed step)")
    ap.add_argument("--quick-dev", action="store_true")
    a = ap.parse_args()
    cfg = load_config(quick_dev=a.quick_dev)
    p = Predictor(cfg)
    out = p.predict([a.t], [a.sensor])
    T = p.meta["T"]
    actual = {h: (float(p.x_clean[a.t + h, a.sensor, 0]) if a.t + h < T else None) for h in p.H}
    print(json.dumps({
        "note": "historical benchmark prediction from saved models (not a live forecast)",
        "sensor": a.sensor, "t": a.t,
        "predictions_by_horizon_steps": {m: dict(zip(map(str, p.H), map(float, v[0])))
                                         for m, v in out.items()},
        "actual_future_speed": actual,
    }, indent=2))


if __name__ == "__main__":
    main()
