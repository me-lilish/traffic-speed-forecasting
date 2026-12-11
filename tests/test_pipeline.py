"""End-to-end quick-dev pipeline run + genuineness of saved predictions + dashboard loaders.

Runs `run_pipeline.py --quick-dev --no-gru --steps prepare,train,evaluate` (needs the raw
data). Outputs go to *_quickdev folders, never to the final result folders.
"""
import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import ROOT, raw_available

pytestmark = pytest.mark.skipif(not raw_available(), reason="raw data not downloaded")


@pytest.fixture(scope="module")
def quick_run():
    import run_pipeline

    status = run_pipeline.main(["--quick-dev", "--no-gru", "--clean",
                                "--steps", "prepare,train,evaluate"])
    from src.utils.config import load_config

    return status, load_config(quick_dev=True)


def test_pipeline_runs_and_labels_quickdev(quick_run):
    status, cfg = quick_run
    assert all(v["ok"] for k, v in status.items() if isinstance(v, dict))
    assert status["mode"] == "QUICK-DEV (not final)"
    df = pd.read_csv(ROOT / cfg["paths"]["metrics"] / "test_metrics.csv")
    assert set(df.label) == {"QUICK-DEV (not final)"}
    assert set(df.horizon) == {1, 3, 6, 12}
    assert {"persistence", "moving_average", "ridge", "hgb"} <= set(df.model)
    assert df[["MAE", "RMSE"]].notna().all().all()


def test_prepared_split_meta_is_consistent(quick_run):
    _, cfg = quick_run
    meta = json.loads((ROOT / cfg["paths"]["processed"] / "prep_meta.json").read_text())
    b = meta["boundaries"]
    assert b["train"][1] == b["val"][0] and b["val"][1] == b["test"][0] == int(0.85 * meta["T"])
    acc = meta["window_accounting"]
    assert acc["train"]["last_target_t"] < b["val"][0]
    assert acc["val"]["first_target_t"] >= b["val"][0] and acc["val"]["last_target_t"] < b["test"][0]
    assert acc["test"]["first_target_t"] >= b["test"][0]


def test_saved_predictions_equal_model_outputs(quick_run):
    """The dashboard reads test_predictions.npz; recompute a sample from saved models."""
    from src.models.predict import Predictor

    _, cfg = quick_run
    z = np.load(ROOT / cfg["paths"]["predictions"] / "test_predictions.npz")
    pr = Predictor(cfg)
    rng = np.random.default_rng(0)
    ti = rng.integers(0, len(z["times"]), 20)
    si = rng.integers(0, pr.meta["N"], 20)
    out = pr.predict(z["times"][ti], si)
    for m, v in out.items():
        np.testing.assert_allclose(v, z[f"pred_{m}"][ti, si], rtol=1e-4, atol=1e-3)
    # actual targets are the true future speeds
    H = list(z["horizons"])
    for k in range(5):
        for j, h in enumerate(H):
            assert z["y"][ti[k], si[k], j] == pr.x_clean[z["times"][ti[k]] + h, si[k], 0]


def test_dashboard_imports_and_loads(quick_run):
    import app

    assert "QUICK-DEV" in app.available_modes()
    art = app.load_artifacts("QUICK-DEV")
    assert art["y"].shape == art["pred"]["persistence"].shape
    ex = app.forecast_example(art, sensor=1, t_index=5, horizon_steps=12)
    assert ex["target_t"] == ex["t"] + 12
    assert set(ex["preds"]) == set(art["pred"])
    np.testing.assert_allclose(ex["preds"]["persistence"], ex["hist_speed"][-1], rtol=1e-6)
    if art["edges"] is not None:
        G, pos = app.graph_layout(art["edges"], 307)
        assert len(pos) == 307
