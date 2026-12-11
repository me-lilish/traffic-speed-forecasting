"""Baselines, learned models (shapes, save/load) and metric calculations."""
import numpy as np
import pytest

from src.models.baselines import MovingAverageBaseline, PersistenceBaseline
from src.models.evaluate import condition_labels, metrics_table, per_sensor_mae, regression_metrics
from src.models.train import (GRUForecaster, HGBForecaster, RidgeForecaster, load_sklearn,
                              save_sklearn, torch_available)

HS = [1, 3, 6, 12]


def test_persistence_and_moving_average(synthetic_tensor):
    x = synthetic_tensor
    t, s = np.array([50, 51]), np.array([0, 4])
    p = PersistenceBaseline().predict(x, t, s, HS)
    assert p.shape == (2, 4)
    assert np.all(p[0] == x[50, 0, 0])
    m = MovingAverageBaseline(12).predict(x, t, s, HS)
    assert np.isclose(m[1, 0], x[40:52, 4, 0].mean(), rtol=1e-5)


def test_metrics_known_values():
    y = np.array([10.0, 20.0, 30.0, 0.0])
    p = np.array([12.0, 18.0, 33.0, 1.0])
    r = regression_metrics(y, p, mape_min_actual=5.0)
    assert np.isclose(r["MAE"], (2 + 2 + 3 + 1) / 4)
    assert np.isclose(r["RMSE"], np.sqrt((4 + 4 + 9 + 1) / 4))
    assert r["mape_excluded"] == 1  # the zero actual
    assert np.isclose(r["MAPE"], 100 * np.mean([2 / 10, 2 / 20, 3 / 30]))
    assert np.isclose(r["WAPE"], 100 * 8 / 60)
    ss_tot = np.sum((y - y.mean()) ** 2)
    assert np.isclose(r["R2"], 1 - 18 / ss_tot)


def test_metrics_perfect_and_mismatch():
    y = np.arange(10.0) + 10
    assert regression_metrics(y, y)["MAE"] == 0
    assert regression_metrics(y, y)["R2"] == 1
    with pytest.raises(ValueError):
        regression_metrics(y, y[:5])


def test_metrics_table_relative_to_persistence():
    rng = np.random.default_rng(0)
    y = rng.normal(60, 5, (100, 4))
    m = np.ones_like(y, bool)
    preds = {"persistence": y + 2, "good": y + 1}
    df = metrics_table(y, m, preds, HS, 5.0, "test")
    g = df[df.model == "good"]
    assert np.allclose(g.MAE_vs_persistence_pct, -50)


def test_per_sensor_mae_and_conditions():
    y = np.array([[10.0], [20.0], [30.0]])
    p = np.array([[11.0], [22.0], [30.0]])
    m = np.ones_like(y, bool)
    out = per_sensor_mae(y, m, p, np.array([0, 0, 1]), 3)
    assert np.isclose(out[0, 0], 1.5) and out[1, 0] == 0 and np.isnan(out[2, 0])
    lab = condition_labels(np.array([30.0, 65.0, 65.0]), np.array([31.0, 64.0, 40.0]), 50)
    assert list(lab) == ["congested", "free-flow", "transition"]


def _toy_regression(n=5000, N=6, D=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D)).astype(np.float32)
    s = rng.integers(0, N, n)
    last = rng.normal(60, 3, n).astype(np.float32)
    coef = rng.normal(size=(D, 4))
    sensor_eff = rng.normal(size=(N, 4))
    y = (last[:, None] + X @ coef + sensor_eff[s] + rng.normal(0, 0.05, (n, 4))).astype(np.float32)
    return X, s, last, y


def test_ridge_recovers_linear_relation_and_roundtrips(tmp_path):
    X, s, last, y = _toy_regression()
    r = RidgeForecaster(6, HS, alpha_grid=[1e-3, 1.0])
    r.set_scaling(X)
    for i in range(0, len(X), 1000):  # batched accumulation
        r.partial_fit(X[i:i + 1000], s[i:i + 1000], y[i:i + 1000] - last[i:i + 1000, None])
    m = np.ones_like(y, bool)
    r.select_alpha(X, s, last, y, m)
    r.strip()
    p = r.predict(X, s, last)
    assert p.shape == y.shape
    assert np.mean(np.abs(p - y)) < 0.1
    save_sklearn(r, tmp_path / "r.joblib")
    r2 = load_sklearn(tmp_path / "r.joblib")
    np.testing.assert_allclose(r2.predict(X, s, last), p)


def test_hgb_shapes_and_roundtrip(tmp_path):
    X, s, last, y = _toy_regression(n=3000)
    m = np.ones_like(y, bool)
    h = HGBForecaster(HS, max_iter=30, lr_grid=[0.1], seed=0)
    h.fit_select(X, last, y, m, X[:500], last[:500], y[:500], m[:500], log=lambda *_: None)
    p = h.predict(X[:100], last[:100])
    assert p.shape == (100, 4)
    save_sklearn(h, tmp_path / "h.joblib")
    np.testing.assert_allclose(load_sklearn(tmp_path / "h.joblib").predict(X[:100], last[:100]), p)


@pytest.mark.skipif(not torch_available(), reason="torch not installed")
def test_gru_smoke_and_roundtrip(tmp_path, synthetic_tensor):
    from src.data.preprocessing import ChannelScaler, sensor_encoding
    from src.features.build_features import FeatureBuilder, targets, window_index

    x = synthetic_tensor
    valid = np.ones(x.shape[:2], bool)
    fb = FeatureBuilder(x, ChannelScaler().fit(x, (0, 280)), sensor_encoding(x, (0, 280)), 12)
    t_tr, s_tr = window_index(np.arange(11, 260), 5)
    t_v, s_v = window_index(np.arange(280, 300), 5)
    yv, mv = targets(x, valid, t_v, s_v, HS)
    g = GRUForecaster(5, HS, speed_std=5.0, hidden=8, embed_dim=4, seed=0)
    g.fit(fb, x, valid, t_tr, s_tr, t_v, s_v, yv, mv, epochs=1, batch_size=128,
          samples_per_epoch=500, max_threads=2, log=lambda *_: None)
    p = g.predict(fb, t_v, s_v)
    assert p.shape == (len(t_v), 4) and np.isfinite(p).all()
    g.save(tmp_path / "g.pt")
    g2 = GRUForecaster.load(tmp_path / "g.pt")
    np.testing.assert_allclose(g2.predict(fb, t_v, s_v), p, rtol=1e-5, atol=1e-4)
