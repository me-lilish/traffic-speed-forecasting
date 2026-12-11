"""'Your Own Data' forecasting and video vehicle-speed estimation."""
import io

import numpy as np
import pandas as pd
import pytest

from src.models.custom_input import (out_of_training_range, validate_window, virtual_time)
from src.vision.vehicle_speed import (TrackPoint, TrapConfig, crossing_frame, fill_short_gaps,
                                      speeds_from_tracks)
from tests.conftest import ROOT

FINAL_READY = (ROOT / "outputs/predictions/test_predictions.npz").exists() and \
    (ROOT / "models/hgb_nospatial.joblib").exists()
WEIGHTS_READY = (ROOT / "models/vision/yolov8n.pt").exists()


# ----------------------------------------------------------------------------- custom input
def test_virtual_time_keeps_cycle_position():
    for day in range(7):
        for step in (0, 5, 11, 96, 287):
            t = virtual_time(day, step)
            assert t >= 11 and t % 288 == step and (t // 288) % 7 == day
    with pytest.raises(ValueError):
        virtual_time(7, 0)


def test_validate_window():
    good = np.tile([60.0, 200.0, 0.05], (12, 1))
    assert validate_window(good) == []
    assert validate_window(good[:10])  # wrong shape
    bad = good.copy()
    bad[3, 2] = 1.5
    assert any("occupancy" in p for p in validate_window(bad))
    bad = good.copy()
    bad[0, 0] = np.nan
    assert validate_window(bad)
    hi = good.copy()
    hi[:, 1] = 1500.0
    assert validate_window(hi) == [] and out_of_training_range(hi)


def test_parse_window_csv_and_roundtrip():
    import app

    csv = "speed,flow,occupancy\n" + "\n".join(f"{60 + i},{100 + i},0.05" for i in range(12))
    w = app.parse_window_csv(io.StringIO(csv))
    assert w.shape == (12, 3) and w[0, 0] == 60 and w[-1, 1] == 111
    np.testing.assert_allclose(app.frame_to_window(app.window_frame(w)), w)
    with pytest.raises(ValueError):
        app.parse_window_csv(io.StringIO("speed,flow\n1,2\n"))


@pytest.mark.skipif(not FINAL_READY, reason="final artifacts not built")
def test_custom_forecast_reproduces_saved_test_predictions():
    """A real test window entered as 'own data' must give the same predictions as the pipeline."""
    from src.models.custom_input import forecast_from_window, load_custom_artifacts
    from src.utils.config import load_config

    cfg = load_config()
    art = load_custom_artifacts(cfg)
    x = np.load(ROOT / "data/processed/x_clean.npy", mmap_mode="r")
    z = np.load(ROOT / "outputs/predictions/test_predictions.npz")
    rng = np.random.default_rng(7)
    for _ in range(5):
        i = int(rng.integers(len(z["times"])))
        s = int(rng.integers(307))
        t = int(z["times"][i])
        out = forecast_from_window(art, np.asarray(x[t - 11:t + 1, s, :]), s, (t // 288) % 7, t % 288)
        assert set(out) >= {"persistence", "moving_average", "hgb_nospatial"}
        for m, v in out.items():
            np.testing.assert_allclose(v, z[f"pred_{m}"][i, s], atol=1e-3)


# ----------------------------------------------------------------------------- vision maths
def test_crossing_frame_interpolates():
    frames = np.array([0, 1, 2, 3], float)
    assert crossing_frame(frames, np.array([0, 10, 20, 30.0]), 15) == pytest.approx(1.5)
    assert crossing_frame(frames, np.array([30, 20, 10, 0.0]), 15) == pytest.approx(1.5)
    assert crossing_frame(frames, np.array([0, 1, 2, 3.0]), 15) is None


def _track(frames, ys, x=100.0, h=40.0, cls=2):
    return [TrackPoint(int(f), x - 20, y - h, x + 20, y, cls, 0.9) for f, y in zip(frames, ys)]


def test_speeds_from_tracks_known_values():
    fps, H = 25.0, 1000
    cfg = TrapConfig(line_a=0.2, line_b=0.7, distance_m=50.0)  # lines at y=200 and y=700
    # vehicle 1: 10 px/frame downward -> 500 px in 50 frames = 2 s -> 25 m/s = 90 km/h
    f1 = np.arange(0, 80)
    t1 = _track(f1, 150 + 10 * f1)
    # vehicle 2: 20 px/frame upward -> 25 frames = 1 s -> 50 m/s = 180 km/h, direction B->A
    f2 = np.arange(0, 40)
    t2 = _track(f2, 760 - 20 * f2, x=300, cls=7)
    # vehicle 3: never reaches line B
    t3 = _track(np.arange(0, 10), 150 + 10 * np.arange(0, 10), x=500)
    df = speeds_from_tracks({1: t1, 2: t2, 3: t3}, cfg, fps, 640, H).set_index("vehicle_id")
    assert df.loc[1, "speed_kmh"] == pytest.approx(90.0, rel=1e-6)
    assert df.loc[1, "direction"] == "A->B" and df.loc[1, "type"] == "car"
    assert df.loc[2, "speed_kmh"] == pytest.approx(180.0, rel=1e-6)
    assert df.loc[2, "direction"] == "B->A" and df.loc[2, "type"] == "truck"
    assert df.loc[3, "status"] == "did not cross both lines" and pd.isna(df.loc[3, "speed_kmh"])


def test_implausible_speed_is_flagged_not_hidden():
    cfg = TrapConfig(0.2, 0.7, distance_m=500.0)
    f = np.arange(0, 20)
    df = speeds_from_tracks({1: _track(f, 150 + 60 * f)}, cfg, 25.0, 640, 1000)
    assert df.loc[0, "speed_kmh"] > 250 and df.loc[0, "status"].startswith("implausible")


def test_vertical_lines_use_x_coordinate():
    cfg = TrapConfig(0.25, 0.75, distance_m=10.0, orientation="vertical")
    # ground x = 10k + 20 crosses x=250 (k=23) and x=750 (k=73)
    pts = [TrackPoint(int(k), 10 * k, 300, 10 * k + 40, 340, 2, 0.9) for k in range(0, 90)]
    df = speeds_from_tracks({1: pts}, cfg, 30.0, 1000, 600)
    # 500 px / 10 px per frame = 50 frames = 1.667 s -> 6 m/s = 21.6 km/h
    assert df.loc[0, "speed_kmh"] == pytest.approx(21.6, rel=1e-6)


def test_trap_config_validation():
    with pytest.raises(ValueError):
        TrapConfig(0.5, 0.52, 10).validate()
    with pytest.raises(ValueError):
        TrapConfig(0.2, 0.8, 0).validate()
    with pytest.raises(ValueError):
        TrapConfig(0.0, 0.8, 10).validate()
    with pytest.raises(ValueError):
        TrapConfig(0.2, 0.8, 10, orientation="diagonal").validate()


def test_fill_short_gaps_only_for_short_gaps():
    pts = _track([0, 1, 3, 10], [100, 110, 130, 200])
    filled = fill_short_gaps(pts)
    assert [p.frame for p in filled] == [0, 1, 2, 3, 10]
    assert filled[2].y2 == pytest.approx(120)


# ----------------------------------------------------------------------------- end to end
@pytest.mark.skipif(not WEIGHTS_READY, reason="detector weights not downloaded")
def test_synthetic_video_end_to_end(tmp_path):
    from src.vision.synthetic import make_synthetic_video
    from src.vision.vehicle_speed import track_video, write_annotated_video

    info = make_synthetic_video(tmp_path / "demo.mp4")
    cfg = TrapConfig(info["line_a"], info["line_b"], info["distance_m"])
    res = track_video(info["path"], cfg)
    m = res.measurements[res.measurements.status == "measured"]
    assert len(m) == 2
    down = m[m.direction == "A->B"].speed_kmh.iloc[0]
    up = m[m.direction == "B->A"].speed_kmh.iloc[0]
    assert down == pytest.approx(info["expected_kmh_down"], rel=0.03)
    assert up == pytest.approx(info["expected_kmh_up"], rel=0.03)
    out = write_annotated_video(info["path"], res, cfg, tmp_path / "ann.mp4")
    assert out.exists() and out.stat().st_size > 10_000
