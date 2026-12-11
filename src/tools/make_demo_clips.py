"""Make short annotated demo clips + still frames for the presentation.

* real:      VS13 held-out clip CitroenC4Picasso_80 (true 80 km/h), lines 72 % / 88 %,
             distance = the value calibrated on the dataset's TRAIN clips only
             (outputs/metrics/vs13_validation_summary.json), trimmed around the crossing,
             1280x720, shown at HALF speed.
* synthetic: the known-speed synthetic video (36 / 54 km/h), already annotated.

Run:  .venv\\Scripts\\python.exe -m src.tools.make_demo_clips
"""
from __future__ import annotations

import json

import imageio.v2 as imageio
import numpy as np

from src.utils.config import PROJECT_ROOT
from src.vision.vehicle_speed import TrapConfig, track_video, write_annotated_video

OUT = PROJECT_ROOT / "outputs" / "video"


def trim_resize(src, dst, t0, t1, fps_in, slow=2.0, size=(1280, 720), still=None, still_t=None):
    import cv2

    rd = imageio.get_reader(str(src))
    wr = imageio.get_writer(str(dst), fps=fps_in / slow, codec="libx264", quality=7,
                            pixelformat="yuv420p", macro_block_size=2)
    best = None
    try:
        for i, fr in enumerate(rd):
            t = i / fps_in
            if t < t0:
                continue
            if t > t1:
                break
            small = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
            wr.append_data(small)
            if still_t is not None and (best is None or abs(t - still_t) < best[0]):
                best = (abs(t - still_t), small)
    finally:
        wr.close()
        rd.close()
    if still and best is not None:
        imageio.imwrite(str(still), best[1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ = json.loads((PROJECT_ROOT / "outputs/metrics/vs13_validation_summary.json").read_text())
    d = summ["calibrated_distance_m"]
    clip = PROJECT_ROOT / "data/raw/vs13/CitroenC4Picasso/CitroenC4Picasso_80.MP4"
    cfg = TrapConfig(0.72, 0.88, d, "horizontal", conf=0.25, frame_stride=1, max_seconds=12)
    res = track_video(clip, cfg)
    m = res.measurements[res.measurements.status == "measured"]
    best = m.sort_values("frames_tracked", ascending=False).iloc[0]
    ann = OUT / "vs13_80_annotated_full.mp4"
    write_annotated_video(clip, res, cfg, ann)
    ta, tb = best.t_line_A_s, best.t_line_B_s
    trim_resize(ann, OUT / "demo_real_vs13_80.mp4", ta - 1.2, tb + 0.9, res.fps, slow=2.0,
                still=OUT / "demo_real_vs13_80_still.png", still_t=tb + 0.12)
    info = {"clip": clip.name, "true_kmh": 80.0, "measured_kmh": round(float(best.speed_kmh), 2),
            "distance_m": d, "t_line_A_s": round(float(ta), 3), "t_line_B_s": round(float(tb), 3),
            "shown_at": "half speed"}
    (OUT / "demo_real_vs13_80.json").write_text(json.dumps(info, indent=2))
    print(info)
    syn = OUT / "synthetic_demo_annotated.mp4"
    if syn.exists():
        trim_resize(syn, OUT / "demo_synthetic.mp4", 0, 99, 30.0, slow=1.0,
                    still=OUT / "demo_synthetic_still.png", still_t=2.27)


if __name__ == "__main__":
    main()
