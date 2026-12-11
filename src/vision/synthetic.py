"""Synthetic test video with KNOWN vehicle speeds (for tests and the dashboard demo button).

A bus image (Ultralytics' bundled sample `bus.jpg`, cropped to the bus) is moved across a
plain road background at a constant number of pixels per frame. With line A / line B at
known pixel rows and a chosen real distance, the exact expected speed is

    speed = distance_m / (pixels_between_lines / px_per_frame / fps)

Two vehicles: lane 1 moves DOWN (A->B), lane 2 moves UP (B->A) at a different speed.
This verifies the detection -> tracking -> crossing -> speed chain end to end. It is a
SYNTHETIC check, not a validation of accuracy on real traffic footage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SyntheticSpec:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    line_a: float = 0.35
    line_b: float = 0.85
    distance_m: float = 20.0
    px_per_frame_down: float = 6.0   # lane 1, moving down (A -> B)
    px_per_frame_up: float = 9.0     # lane 2, moving up   (B -> A)
    sprite_width: int = 260

    def expected_kmh(self, px_per_frame: float) -> float:
        px = (self.line_b - self.line_a) * self.height
        seconds = px / px_per_frame / self.fps
        return self.distance_m / seconds * 3.6


def _bus_sprite(width: int) -> np.ndarray:
    import cv2
    import ultralytics

    p = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    img = cv2.imread(str(p))[:, :, ::-1]
    crop = img[231:756, 22:805]  # bus box found by YOLOv8n on this image (conf 0.87)
    h = int(round(crop.shape[0] * width / crop.shape[1]))
    return cv2.resize(crop, (width, h), interpolation=cv2.INTER_AREA)


def _background(spec: SyntheticSpec) -> np.ndarray:
    import cv2

    bg = np.full((spec.height, spec.width, 3), 70, np.uint8)
    cv2.rectangle(bg, (0, 0), (90, spec.height), (60, 110, 60), -1)
    cv2.rectangle(bg, (spec.width - 90, 0), (spec.width, spec.height), (60, 110, 60), -1)
    for y in range(0, spec.height, 60):  # dashed centre line
        cv2.rectangle(bg, (spec.width // 2 - 4, y), (spec.width // 2 + 4, y + 30),
                      (230, 230, 230), -1)
    return bg


def make_synthetic_video(out_path: str | Path, spec: SyntheticSpec | None = None) -> dict:
    """Write the video (H.264 mp4) and return ground-truth speeds per lane."""
    import imageio.v2 as imageio

    spec = spec or SyntheticSpec()
    sprite = _bus_sprite(spec.sprite_width)
    sh, sw = sprite.shape[:2]
    bg = _background(spec)
    H = spec.height
    lane1_x, lane2_x = 160, spec.width - 160 - sw
    # lane 1: bottom edge travels from (line_a*H - 40) down to (line_b*H + 40)
    b1_start, b1_end = spec.line_a * H - 40, spec.line_b * H + 40
    # lane 2: bottom edge travels from (line_b*H + 40) up to (line_a*H - 40), starts later
    b2_start, b2_end = spec.line_b * H + 40, spec.line_a * H - 40
    n1 = int(np.ceil((b1_end - b1_start) / spec.px_per_frame_down))
    n2 = int(np.ceil((b2_start - b2_end) / spec.px_per_frame_up))
    lane2_delay = 20
    n_frames = max(n1, lane2_delay + n2) + 10
    writer = imageio.get_writer(str(out_path), fps=spec.fps, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=2)
    try:
        for f in range(n_frames):
            frame = bg.copy()
            for x, bottom, active in (
                (lane1_x, b1_start + spec.px_per_frame_down * f, f <= n1),
                (lane2_x, b2_start - spec.px_per_frame_up * (f - lane2_delay),
                 lane2_delay <= f <= lane2_delay + n2),
            ):
                if not active:
                    continue
                top = int(round(bottom)) - sh
                y0, y1 = max(0, top), min(H, top + sh)
                if y1 > y0:
                    frame[y0:y1, x:x + sw] = sprite[y0 - top:y1 - top]
            writer.append_data(frame)
    finally:
        writer.close()
    return {"path": str(out_path), "frames": n_frames, "fps": spec.fps,
            "expected_kmh_down": spec.expected_kmh(spec.px_per_frame_down),
            "expected_kmh_up": spec.expected_kmh(spec.px_per_frame_up),
            "line_a": spec.line_a, "line_b": spec.line_b, "distance_m": spec.distance_m}
