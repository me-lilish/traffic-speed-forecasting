"""External-test tools: VS13 parsing/extraction safety, PEMS08 model adaptation, samples."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.tools.vs13_validation import analyse, parse_annotation, safe_extract
from tests.conftest import ROOT

MODELS_READY = (ROOT / "models/ridge.joblib").exists() and (ROOT / "models/hgb.joblib").exists()


def test_parse_annotation(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("101.0 7.49")
    assert parse_annotation(p) == (101.0, 7.49)
    p.write_text("oops")
    with pytest.raises(ValueError):
        parse_annotation(p)


def test_safe_extract_rejects_path_traversal(tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        safe_extract(z, tmp_path / "out")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as f:
        f.writestr("clips/a.txt", "50.0 1.0")
    safe_extract(good, tmp_path / "out2")
    assert (tmp_path / "out2/clips/a.txt").read_text() == "50.0 1.0"


def test_vs13_calibration_uses_train_only(tmp_path):
    """Perfect timings for an 18 m trap: calibration recovers 18 m, test error is zero, and
    corrupting a VALID clip's true speed does not change the calibrated distance."""
    v = np.array([40.0, 60.0, 80.0, 100.0, 50.0, 70.0])
    dt = 18.0 / (v / 3.6)
    df = pd.DataFrame({"clip": [f"c{i}" for i in range(6)],
                       "split": ["train"] * 4 + ["valid"] * 2, "v_true_kmh": v, "dt_s": dt})
    s1 = analyse(df.copy(), tmp_path)
    assert s1["calibrated_distance_m"] == pytest.approx(18.0, abs=1e-3)
    assert s1["test_valid"]["MAE"] == pytest.approx(0.0, abs=1e-6)
    df2 = df.copy()
    df2.loc[5, "v_true_kmh"] = 300.0
    s2 = analyse(df2, tmp_path)
    assert s2["calibrated_distance_m"] == s1["calibrated_distance_m"]


@pytest.mark.skipif(not MODELS_READY, reason="final models not built")
def test_transfer_adapt_models_shapes():
    from run_pipeline import load_models
    from src.tools.transfer_pems08 import adapt_models
    from src.utils.config import load_config

    models = load_models(load_config(), 307)
    ad = adapt_models(models, 170)
    assert ad["ridge"].sensor_w_.shape == (170, 4)
    np.testing.assert_allclose(ad["ridge"].sensor_w_[0], models["ridge"].sensor_w_.mean(0))
    assert models["ridge"].sensor_w_.shape == (307, 4)  # original untouched
    if "gru" in ad:
        assert ad["gru"].net.emb.weight.shape[0] == 170
        assert models["gru"].net.emb.weight.shape[0] == 307


def test_sample_csvs_are_valid_windows():
    d = ROOT / "samples/your_own_data"
    if not (d / "samples.json").exists():
        pytest.skip("samples not generated")
    from src.models.custom_input import validate_window

    for r in json.loads((d / "samples.json").read_text()):
        w = pd.read_csv(d / r["file"])[["speed", "flow", "occupancy"]].to_numpy()
        assert validate_window(w) == []
        assert abs(w[-1, 0] - r["speed_now"]) < 0.06
