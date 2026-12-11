"""Video-only dashboard helpers and the speed-trap improvements (margin, motion, smoothing,
aerial ground point)."""
import numpy as np
import pandas as pd
import pytest

from src.vision.vehicle_speed import (TrackPoint, TrapConfig, dominant_motion, ground_point,
                                      margin_kmh, smooth_coords, speeds_from_tracks)


def test_margin_combines_method_and_distance_uncertainty():
    assert margin_kmh(80, 2.6, 0) == pytest.approx(2.6)
    assert margin_kmh(80, 0.0, 5) == pytest.approx(4.0)          # 5 % of 80
    assert margin_kmh(80, 2.6, 5) == pytest.approx(np.hypot(2.6, 4.0))


def test_dominant_motion_suggests_line_orientation():
    down = {1: [TrackPoint(k, 100, 10 * k, 140, 10 * k + 30, 2, .9) for k in range(10)]}
    side = {1: [TrackPoint(k, 10 * k, 100, 10 * k + 40, 130, 2, .9) for k in range(10)]}
    assert dominant_motion(down)["suggested"] == "horizontal"
    assert dominant_motion(side)["suggested"] == "vertical"
    assert dominant_motion({})["suggested"] is None


def test_smoothing_keeps_linear_motion_and_reduces_jitter():
    f = np.arange(20, dtype=float)
    lin = 5.0 * f
    np.testing.assert_allclose(smooth_coords(f, lin, 5)[2:-2], lin[2:-2])
    jitter = lin + np.where(f % 2 == 0, 3.0, -3.0)
    assert np.abs(smooth_coords(f, jitter, 5)[2:-2] - lin[2:-2]).max() < 3.0
    np.testing.assert_allclose(smooth_coords(f, jitter, 1), jitter)


def test_smoothed_speed_is_unbiased_for_constant_speed():
    fps, H = 25.0, 1000
    cfg = TrapConfig(0.2, 0.7, distance_m=50.0)
    f = np.arange(0, 80)
    pts = [TrackPoint(int(k), 80, 150 + 10 * k - 40, 120, 150 + 10 * k, 2, .9) for k in f]
    for w in (1, 3, 5):
        df = speeds_from_tracks({1: pts}, cfg, fps, 640, H, smooth_window=w)
        assert df.loc[0, "speed_kmh"] == pytest.approx(90.0, rel=1e-6)


def test_aerial_view_uses_box_centre():
    p = TrackPoint(0, 0, 0, 40, 20, 110, .9)
    assert ground_point(p, "aerial") == (20.0, 10.0)
    assert ground_point(p, "road") == (20.0, 20.0)
    with pytest.raises(ValueError):
        TrapConfig(0.2, 0.7, 10, view="satellite").validate()


def test_speed_app_table_and_units():
    import speed_app

    df = pd.DataFrame({"vehicle_id": [1, 2], "type": ["car", "truck"],
                       "status": ["measured", "did not cross both lines"],
                       "speed_kmh": [100.0, np.nan], "direction": ["A->B", None],
                       "travel_time_s": [1.0, np.nan]})
    df = speed_app.add_margins(df, 2.6, 5.0)
    assert df.margin_kmh.iloc[0] == pytest.approx(np.hypot(2.6, 5.0))
    t = speed_app.results_table(df, "mph", limit=60)
    assert t["Speed (mph)"].iloc[0] == pytest.approx(62.1, abs=0.05)
    assert t["Over limit?"].iloc[0] == "YES" and t["Over limit?"].iloc[1] == ""
    assert 1.0 < speed_app.method_band_kmh() < 5.0
