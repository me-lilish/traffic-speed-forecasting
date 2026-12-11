"""Validate the video speed trap on REAL footage with speed-meter ground truth (VS13 dataset).

VS13 (S. Djukanovic, N. Bulatovic, I. Cavor, "A dataset for audio-video based vehicle speed
estimation", TELFOR 2022; https://slobodan.ucg.ac.me/science/vs13): one vehicle per 10-s,
1920x1080, 29.97-fps clip from a roadside GoPro; speed held by cruise control. Each clip has
an annotation file "<speed km/h> <pass-by time s>". We use the Citroen C4 Picasso subset
(23 clips, 35-101 km/h) and the dataset's OWN Train_valid_split.txt.

In these clips the car drives TOWARD the camera along the road, so its road-contact point
moves DOWN the image: two horizontal lines are used (A at 72 %, B at 88 % of frame height,
both on the road surface, fixed before looking at any result).

The road has NO marked reference distance and no camera calibration is given, so the line
distance is CALIBRATED, not measured:
1. every clip: detect + track, time the car between the lines -> dt_i (s);
2. calibration on the dataset's "train" clips only: d = median(v_true_i * dt_i) (metres);
3. test on its "valid" clips: v_hat = d / dt_i, compared with v_true_i.
The camera was moved between some recordings (per the dataset page); one fixed calibration
does not model that, so this is a conservative check. Annotation pass-by times are NOT used.

Run:  .venv\\Scripts\\python.exe -m src.tools.vs13_validation data/raw/vs13/CitroenC4Picasso
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT

LINE_A, LINE_B = 0.72, 0.88


def safe_extract(zip_path: Path, dest: Path) -> Path:
    """Extract with a path-traversal check (archive is untrusted)."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest)):
                raise ValueError(f"unsafe path in archive: {info.filename}")
        z.extractall(dest)
    return dest


def parse_annotation(path: Path) -> tuple[float, float]:
    """VS13 annotation: '<speed km/h> <pass-by time s>'."""
    parts = path.read_text(encoding="utf-8", errors="replace").split()
    if len(parts) < 2:
        raise ValueError(f"unexpected annotation format in {path.name}: {parts}")
    return float(parts[0]), float(parts[1])


def measure_clip(path: Path, model) -> dict:
    from src.vision.vehicle_speed import TrapConfig, track_video

    cfg = TrapConfig(LINE_A, LINE_B, distance_m=1.0, orientation="horizontal", conf=0.25,
                     frame_stride=1, max_seconds=12)
    res = track_video(path, cfg, model)
    dfm = res.measurements
    meas = dfm[dfm.status != "did not cross both lines"]
    out = {"n_tracks": int(len(dfm)), "fps": res.fps, "dt_s": None, "direction": None,
           "type": None, "frames_tracked": None}
    if len(meas):
        best = meas.sort_values("frames_tracked", ascending=False).iloc[0]
        out.update(dt_s=float(best.travel_time_s), direction=best.direction, type=best.type,
                   frames_tracked=int(best.frames_tracked))
    return out


def main(folder: str):
    from src.models.evaluate import regression_metrics
    from src.vision.vehicle_speed import load_detector

    folder = Path(folder)
    split = dict(line.split() for line in (folder / "Train_valid_split.txt")
                 .read_text(encoding="utf-8").splitlines() if line.strip())
    model = load_detector()
    rows = []
    for i, clip in enumerate(sorted(folder.glob("*.MP4"))):
        v, passby = parse_annotation(clip.with_suffix(".txt"))
        r = {"clip": clip.stem, "split": split.get(clip.stem, "?"), "v_true_kmh": v}
        r.update(measure_clip(clip, model))
        rows.append(r)
        print(f"[{i + 1}] {clip.stem} ({r['split']}): v={v} dt={r['dt_s']} dir={r['direction']}",
              flush=True)
    out = PROJECT_ROOT / "outputs" / "metrics"
    df = pd.DataFrame(rows)
    df.to_csv(out / "vs13_raw_timings.csv", index=False)  # saved before any analysis
    analyse(df, out)


def leave_one_out(df: pd.DataFrame) -> dict:
    """Margin of error over ALL clips: each clip is predicted with a distance calibrated on the
    other clips only (median of v*dt over the rest)."""
    d = (df.v_true_kmh / 3.6 * df.dt_s).to_numpy()
    v = df.v_true_kmh.to_numpy()
    dt = df.dt_s.to_numpy()
    pred = np.array([np.median(np.delete(d, k)) / dt[k] * 3.6 for k in range(len(d))])
    e = pred - v
    pct = e / v * 100
    return {"n": int(len(e)), "MAE_kmh": round(float(np.abs(e).mean()), 3),
            "RMSE_kmh": round(float(np.sqrt((e ** 2).mean())), 3),
            "MAPE_pct": round(float(np.abs(pct).mean()), 3),
            "bias_kmh": round(float(e.mean()), 3),
            "max_abs_error_kmh": round(float(np.abs(e).max()), 3),
            "share_within_2kmh": round(float((np.abs(e) <= 2).mean()), 3),
            "share_within_3kmh": round(float((np.abs(e) <= 3).mean()), 3),
            "approx_95pct_band_kmh": round(float(1.96 * e.std(ddof=1)), 3) if len(e) > 1 else None,
            "errors_kmh": [round(float(x), 2) for x in e]}


def analyse(df: pd.DataFrame, out: Path):
    from src.models.evaluate import regression_metrics

    ok = df.dt_s.notna()
    df["d_eff_m"] = np.where(ok, df.v_true_kmh / 3.6 * df.dt_s, np.nan)
    d = float(df[(df.split == "train") & ok].d_eff_m.median())   # calibration: train only
    df["v_hat_kmh"] = np.where(ok, d / df.dt_s * 3.6, np.nan)
    df["err_kmh"] = df.v_hat_kmh - df.v_true_kmh
    cal = df[(df.split == "train") & ok]
    test = df[(df.split == "valid") & ok]
    m_test = regression_metrics(test.v_true_kmh, test.v_hat_kmh, 0.0)
    m_train = regression_metrics(cal.v_true_kmh, cal.v_hat_kmh, 0.0)
    summary = {
        "label": "VS13 Citroen C4 Picasso, calibrate-on-train / test-on-valid (dataset split)",
        "lines": [LINE_A, LINE_B], "clips": int(len(df)), "clips_measured": int(ok.sum()),
        "calibrated_distance_m": round(d, 3),
        "d_eff_spread_train_m": {"min": round(float(cal.d_eff_m.min()), 2),
                                 "median": round(d, 2), "max": round(float(cal.d_eff_m.max()), 2),
                                 "cv_pct": round(float(cal.d_eff_m.std() / cal.d_eff_m.mean() * 100), 1)},
        "test_valid": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m_test.items()},
        "train_in_sample": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m_train.items()},
        "not_measured": df.loc[~ok, "clip"].tolist(),
        "max_abs_error_valid_kmh": round(float(test.err_kmh.abs().max()), 2),
        "leave_one_out_all_clips": leave_one_out(df[ok]),
    }
    df.round(3).to_csv(out / "vs13_validation_per_clip.csv", index=False)
    (out / "vs13_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(df[["clip", "split", "v_true_kmh", "dt_s", "d_eff_m", "v_hat_kmh", "err_kmh"]]
          .round(2).to_string(index=False))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--analyse-only":
        out = PROJECT_ROOT / "outputs" / "metrics"
        analyse(pd.read_csv(out / "vs13_raw_timings.csv"), out)
    else:
        main(sys.argv[1])
