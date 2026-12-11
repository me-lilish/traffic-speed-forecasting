"""Raw data dimensions, channel mapping by name, speed target selection, graph ids."""
import numpy as np
import pandas as pd
import pytest

from src.data.loading import CHANNELS, SPEED, series_to_tensor
from src.features.build_features import targets
from tests.conftest import raw_available

needs_raw = pytest.mark.skipif(not raw_available(), reason="raw data not downloaded")


def test_channel_order_and_speed_index():
    assert CHANNELS == ("speed", "flow", "occupancy")
    assert SPEED == 0


def test_series_to_tensor_selects_by_name_not_position():
    # columns deliberately in a different order than CHANNELS
    df = pd.DataFrame({
        "flow": [[100.0, 200.0], [110.0, 210.0]],
        "occupancy": [[0.1, 0.2], [0.11, 0.21]],
        "speed": [[60.0, 65.0], [61.0, 66.0]],
    })
    x = series_to_tensor(df)
    assert x.shape == (2, 2, 3)
    np.testing.assert_allclose(x[..., CHANNELS.index("speed")], [[60, 65], [61, 66]])
    np.testing.assert_allclose(x[..., CHANNELS.index("flow")], [[100, 200], [110, 210]])


def test_series_to_tensor_missing_channel_raises():
    with pytest.raises(KeyError):
        series_to_tensor(pd.DataFrame({"flow": [[1.0]], "occupancy": [[0.1]]}))


def test_targets_are_future_speed(synthetic_tensor):
    x = synthetic_tensor
    valid = np.ones(x.shape[:2], bool)
    t = np.array([20, 30])
    s = np.array([1, 3])
    y, m = targets(x, valid, t, s, [1, 3, 6, 12])
    for i in range(2):
        for j, h in enumerate([1, 3, 6, 12]):
            assert y[i, j] == x[t[i] + h, s[i], SPEED]
    assert m.all()


@needs_raw
def test_raw_dimensions_and_channels():
    from src.data.loading import load_edges, load_series
    from src.utils.config import load_config

    cfg = load_config()
    x = load_series(cfg)
    assert x.shape == (16992, 307, 3)
    sp, fl, oc = x[..., 0], x[..., 1], x[..., 2]
    # value-based plausibility of the NAME-based mapping
    assert 40 <= np.median(sp) <= 75          # freeway speed in mph
    assert oc.min() >= 0 and oc.max() <= 1     # occupancy is a fraction
    assert np.mean(np.abs(fl - np.round(fl)) > 1e-9) < 0.05  # flow ~ vehicle counts
    assert np.corrcoef(sp.ravel()[::11], oc.ravel()[::11])[0, 1] < 0  # speed falls as occ rises
    e = load_edges(cfg)
    assert set(e.columns) >= {"from_id", "to_id", "cost"}
    assert e[["from_id", "to_id"]].to_numpy().max() < 307
    assert e[["from_id", "to_id"]].to_numpy().min() >= 0
