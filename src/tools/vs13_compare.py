"""Compare speed-trap settings on VS13 cars WITHOUT overfitting.

Protocol (fixed before running):
* Detection + tracking is run ONCE per clip with fixed settings (YOLOv8n, conf 0.25, every
  frame); the tracks are cached so different post-processing can be compared on identical
  detections.
* Candidate post-processing: track smoothing window in {1 (off), 3, 5} samples.
* Accuracy per car = leave-one-out: each clip's line distance is learned from the OTHER clips
  of the same car only, never from the clip being scored.
* Decision rule: choose the window on the DEVELOPMENT car (Citroen C4 Picasso); then report
  the HOLD-OUT car (Opel Insignia) for every window, with the chosen one as the official
  hold-out result. The hold-out car is never used to choose anything.

Run:  python -m src.tools.vs13_compare <clip folder> <name> <lineA> <lineB>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT
from src.vision.vehicle_speed import TrapConfig, speeds_from_tracks, track_video, video_info

WINDOWS = (1, 3, 5)


def run_tracks(folder: Path, line_a: float, line_b: float, cache: Path) -> list[dict]:
    from src.vision.vehicle_speed import load_detector

    if cache.exists():
        return pickle.loads(cache.read_bytes())
    model = load_detector()
    cfg = TrapConfig(line_a, line_b, 1.0, "horizontal", conf=0.25, frame_stride=1, max_seconds=12)
    out = []
    for i, clip in enumerate(sorted(folder.glob("*.MP4"))):
        v, _ = (float(x) for x in clip.with_suffix(".txt").read_text().split()[:2])
        res = track_video(clip, cfg, model)
        out.append({"clip": clip.stem, "v_true": v, "fps": res.fps, "w": res.width,
                    "h": res.height, "tracks": res.tracks})
        print(f"[{i + 1}] {clip.stem}: {len(res.tracks)} tracks", flush=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def crossing_times(items, line_a, line_b, window):
    cfg = TrapConfig(line_a, line_b, 1.0, "horizontal")
    dts = []
    for it in items:
        df = speeds_from_tracks(it["tracks"], cfg, it["fps"], it["w"], it["h"], smooth_window=window)
        m = df[df.status != "did not cross both lines"].sort_values("frames_tracked", ascending=False)
        dts.append(float(m.travel_time_s.iloc[0]) if len(m) else np.nan)
    return np.array(dts)


def loo(v, dt):
    ok = ~np.isnan(dt)
    v, dt = v[ok], dt[ok]
    d = v / 3.6 * dt
    pred = np.array([np.median(np.delete(d, k)) / dt[k] * 3.6 for k in range(len(d))])
    e = pred - v
    return {"n": int(len(e)), "missed": int((~ok).sum()), "MAE": round(float(np.abs(e).mean()), 3),
            "RMSE": round(float(np.sqrt((e ** 2).mean())), 3),
            "MAPE": round(float(np.abs(e / v).mean() * 100), 3),
            "max_abs": round(float(np.abs(e).max()), 3), "bias": round(float(e.mean()), 3),
            "within_3": round(float((np.abs(e) <= 3).mean()), 3),
            "band95": round(float(1.96 * e.std(ddof=1)), 3),
            "calibrated_distance_m": round(float(np.median(d)), 3)}


def main(folder, name, line_a, line_b):
    folder = Path(folder)
    out = PROJECT_ROOT / "outputs" / "metrics"
    items = run_tracks(folder, line_a, line_b, out / f"vs13_tracks_{name}.pkl")
    v = np.array([it["v_true"] for it in items])
    res = {"car": name, "lines": [line_a, line_b], "clips": len(items),
           "speed_range": [float(v.min()), float(v.max())],
           "by_window": {w: loo(v, crossing_times(items, line_a, line_b, w)) for w in WINDOWS}}
    (out / f"vs13_compare_{name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
