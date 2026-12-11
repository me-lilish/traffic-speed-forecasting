"""Feature construction and leakage prevention."""
import numpy as np
import pandas as pd

from src.data.preprocessing import ChannelScaler, sensor_encoding
from src.features.build_features import (FeatureBuilder, feature_names, neighbour_weights,
                                         window_index)

L = 12


def _edges():
    return pd.DataFrame({"from_id": [0, 1, 2], "to_id": [1, 2, 3], "cost": [500.0, 800.0, 1200.0]})


def _fb(x, spatial=True):
    sc = ChannelScaler().fit(x, (0, 280))
    enc = sensor_encoding(x, (0, 280))
    W = neighbour_weights(_edges(), x.shape[1]) if spatial else None
    return FeatureBuilder(x, sc, enc, L, W)


def test_feature_count_matches_names(synthetic_tensor):
    fb = _fb(synthetic_tensor)
    t, s = window_index(np.array([50, 60]), 5)
    X = fb.build(t, s)
    assert X.shape == (10, len(feature_names(L, True)))
    assert fb.names[-2:] == ["nbr_speed", "nbr_minus_own"]
    assert np.isfinite(X).all()


def test_no_future_leakage_in_any_feature(synthetic_tensor):
    """Perturb every value AFTER t; features at t must be identical. Train-fitted stats are
    held fixed (they come from a train range that ends before t)."""
    x = synthetic_tensor
    sc = ChannelScaler().fit(x, (0, 280))
    enc = sensor_encoding(x, (0, 280))
    W = neighbour_weights(_edges(), 5)
    t0 = 300
    t, s = window_index(np.array([t0]), 5)
    X1 = FeatureBuilder(x, sc, enc, L, W).build(t, s)
    x2 = x.copy()
    x2[t0 + 1:] = np.random.default_rng(1).normal(0, 50, x2[t0 + 1:].shape)
    X2 = FeatureBuilder(x2, sc, enc, L, W).build(t, s)
    np.testing.assert_array_equal(X1, X2)


def test_lag0_is_value_at_prediction_time(synthetic_tensor):
    x = synthetic_tensor
    fb = _fb(x, spatial=False)
    X = fb.build(np.array([100]), np.array([2]))
    j = fb.names.index("speed_lag0")
    sc = fb.xs
    assert X[0, j] == sc[100, 2, 0]
    j11 = fb.names.index("speed_lag11")
    assert X[0, j11] == sc[89, 2, 0]


def test_neighbour_weights_undirected_and_normalised():
    W = neighbour_weights(_edges(), 5)
    assert np.allclose(W[:4].sum(1), 1.0)
    assert W[4].sum() == 0  # isolated sensor
    assert (W > 0).sum() == 6  # 3 edges, symmetrised
    assert W[0, 1] > 0 and W[1, 0] > 0


def test_isolated_sensor_neighbour_feature_falls_back_to_own(synthetic_tensor):
    fb = _fb(synthetic_tensor)
    X = fb.build(np.array([100]), np.array([4]))
    assert X[0, fb.names.index("nbr_minus_own")] == 0.0


def test_window_before_start_raises(synthetic_tensor):
    fb = _fb(synthetic_tensor)
    import pytest

    with pytest.raises(IndexError):
        fb.build(np.array([5]), np.array([0]))


def test_sensor_id_is_categorical_encoding(synthetic_tensor):
    """No raw integer sensor-id column exists among tabular features."""
    fb = _fb(synthetic_tensor)
    assert not any(n in ("sensor", "sensor_id", "node_id") for n in fb.names)
