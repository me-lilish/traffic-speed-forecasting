"""Vehicle speed estimation from a road video (dashboard page "Video Speed").

Method ("virtual speed trap"):
1. A pretrained COCO object detector (Ultralytics YOLOv8n, CPU) finds cars, motorcycles,
   buses and trucks in each frame; ByteTrack links detections into tracks (one ID per vehicle).
2. The user draws two lines across the road (line A and line B) and enters the real distance
   between them along the road in metres (e.g. measured lane-marking spacing).
3. For each track, the time at which the bottom-centre of its box (where the vehicle touches
   the road) crosses line A and line B is found (linear interpolation between frames).
   speed = distance / (t_B - t_A).

Assumptions / limits (shown in the dashboard):
* static camera; both lines lie on the road surface and the distance is measured ALONG the road
  between them; vehicles travel roughly perpendicular to the lines;
* accuracy depends on the distance entry, frame rate, detection jitter and occlusion; ID
  switches can drop or corrupt a measurement; implausible values are flagged, not hidden.
* This detector is NOT trained on this project's data and is independent of the PEMS04
  forecasting models. YOLOv8 weights/code are AGPL-3.0 (Ultralytics) -- check before any
  commercial use.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# Aerial (drone, straight-down) mode: YOLOv8n-OBB trained on DOTA aerial images.
AERIAL_CLASSES = {9: "large vehicle", 10: "small vehicle"}
AERIAL_OFFSET = 100  # stored class ids for aerial detections are offset to keep names apart
CLASS_NAMES = {**VEHICLE_CLASSES, **{k + AERIAL_OFFSET: v for k, v in AERIAL_CLASSES.items()}}
WEIGHTS = PROJECT_ROOT / "models" / "vision" / "yolov8n.pt"
AERIAL_WEIGHTS = PROJECT_ROOT / "models" / "vision" / "yolov8n-obb.pt"
MAX_PLAUSIBLE_KMH = 250.0


@dataclass
class TrapConfig:
    line_a: float               # position of line A as a fraction (0-1) of frame height/width
    line_b: float               # position of line B
    distance_m: float           # real distance between the lines along the road (metres)
    orientation: str = "horizontal"  # "horizontal" lines (traffic moves up/down the image)
                                     # or "vertical" lines (traffic moves left/right)
    conf: float = 0.30          # detector confidence threshold
    frame_stride: int = 1       # process every k-th frame (faster, coarser timing)
    max_seconds: float = 60.0   # only the first N seconds of video are processed
    imgsz: int = 640            # detector input size; 1280 helps with small / distant vehicles
    smooth_window: int = 1      # moving-average window on each track before timing (1 = off)
    view: str = "road"          # "road": camera beside/above the road (validated on real cars)
                                # "aerial": drone looking straight down (NOT validated)

    def validate(self):
        if self.orientation not in ("horizontal", "vertical"):
            raise ValueError("orientation must be 'horizontal' or 'vertical'")
        for v in (self.line_a, self.line_b):
            if not 0.0 < v < 1.0:
                raise ValueError("line positions must be between 0 and 1 (exclusive)")
        if abs(self.line_a - self.line_b) < 0.05:
            raise ValueError("lines must be at least 5% of the frame apart")
        if not self.distance_m > 0:
            raise ValueError("distance between lines must be > 0 metres")
        if self.view not in ("road", "aerial"):
            raise ValueError("view must be 'road' or 'aerial'")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")


@dataclass
class TrackPoint:
    frame: int
    x1: float
    y1: float
    x2: float
    y2: float
    cls: int
    conf: float


@dataclass
class VideoResult:
    measurements: pd.DataFrame
    fps: float
    width: int
    height: int
    frames_processed: int
    tracks: dict = field(default_factory=dict)
    annotated_path: Path | None = None


# ----------------------------------------------------------------------------- pure maths
def crossing_frame(frames: np.ndarray, coords: np.ndarray, line_px: float) -> float | None:
    """First (fractional) frame at which `coords` crosses `line_px`, by linear interpolation
    between consecutive samples. Returns None if the track never crosses."""
    for i in range(1, len(coords)):
        c0, c1 = coords[i - 1], coords[i]
        if c0 == c1:
            if c0 == line_px:
                return float(frames[i])
            continue
        if (c0 - line_px) * (c1 - line_px) <= 0 and c0 != line_px:
            frac = (line_px - c0) / (c1 - c0)
            return float(frames[i - 1] + frac * (frames[i] - frames[i - 1]))
    return None


def ground_point(p: TrackPoint, view: str = "road") -> tuple[float, float]:
    """Road view: bottom-centre of the box (where the wheels touch the road).
    Aerial view (straight down): the box centre is the vehicle's position on the road."""
    if view == "aerial":
        return (p.x1 + p.x2) / 2.0, (p.y1 + p.y2) / 2.0
    return (p.x1 + p.x2) / 2.0, p.y2


def dominant_motion(tracks: dict[int, list[TrackPoint]], min_points: int = 5) -> dict:
    """Which way do vehicles mostly move in the image? Used to warn when the chosen line
    orientation cannot catch them (e.g. horizontal lines while traffic moves left/right)."""
    dx_tot = dy_tot = 0.0
    n = 0
    for pts in tracks.values():
        if len(pts) < min_points:
            continue
        pts = sorted(pts, key=lambda p: p.frame)
        (x0, y0), (x1, y1) = ground_point(pts[0]), ground_point(pts[-1])
        dx_tot += abs(x1 - x0)
        dy_tot += abs(y1 - y0)
        n += 1
    if n == 0 or dx_tot + dy_tot == 0:
        return {"tracks": n, "suggested": None, "vertical_share": None}
    share = dy_tot / (dx_tot + dy_tot)
    return {"tracks": n, "vertical_share": share,
            "suggested": "horizontal" if share >= 0.5 else "vertical"}


def smooth_coords(frames: np.ndarray, coords: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average of a track coordinate (window in samples, odd). window<=1: off."""
    if window <= 1 or len(coords) < window:
        return coords
    k = window // 2
    out = coords.astype(float).copy()
    for i in range(len(coords)):
        lo, hi = max(0, i - k), min(len(coords), i + k + 1)
        out[i] = coords[lo:hi].mean()
    return out


def speeds_from_tracks(tracks: dict[int, list[TrackPoint]], cfg: TrapConfig, fps: float,
                       width: int, height: int, smooth_window: int = 1) -> pd.DataFrame:
    cfg.validate()
    if fps <= 0:
        raise ValueError("fps must be > 0")
    size = height if cfg.orientation == "horizontal" else width
    la, lb = cfg.line_a * size, cfg.line_b * size
    rows = []
    for tid, pts in tracks.items():
        if len(pts) < 2:
            continue
        pts = sorted(pts, key=lambda p: p.frame)
        frames = np.array([p.frame for p in pts], dtype=float)
        gp = np.array([ground_point(p, cfg.view) for p in pts])
        coord = gp[:, 1] if cfg.orientation == "horizontal" else gp[:, 0]
        coord = smooth_coords(frames, coord, smooth_window)
        fa, fb = crossing_frame(frames, coord, la), crossing_frame(frames, coord, lb)
        cls = int(pd.Series([p.cls for p in pts]).mode().iloc[0])
        row = {"vehicle_id": int(tid), "type": CLASS_NAMES.get(cls, str(cls)),
               "frames_tracked": len(pts), "mean_conf": float(np.mean([p.conf for p in pts])),
               "t_line_A_s": None if fa is None else fa / fps,
               "t_line_B_s": None if fb is None else fb / fps,
               "travel_time_s": None, "speed_kmh": None, "speed_mph": None,
               "direction": None, "status": "did not cross both lines"}
        if fa is not None and fb is not None and fa != fb:
            dt = abs(fb - fa) / fps
            v = cfg.distance_m / dt  # m/s
            row.update(travel_time_s=dt, speed_kmh=v * 3.6, speed_mph=v * 2.236936,
                       direction="A->B" if fb > fa else "B->A", status="measured")
            if v * 3.6 > MAX_PLAUSIBLE_KMH or abs(fb - fa) < 2:
                row["status"] = "implausible (check lines/distance or ID switch)"
        rows.append(row)
    cols = ["vehicle_id", "type", "status", "speed_kmh", "speed_mph", "direction",
            "travel_time_s", "t_line_A_s", "t_line_B_s", "frames_tracked", "mean_conf"]
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------- video io
def video_info(path: str | Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("could not open video (unsupported format or corrupt file)")
    info = {"fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("video contains no readable frames")
    info["first_frame_rgb"] = frame[:, :, ::-1].copy()
    info["duration_s"] = info["frames"] / info["fps"] if info["fps"] > 0 else None
    return info


def get_frame(path: str | Path, t_seconds: float) -> np.ndarray:
    """RGB frame at time t (clamped to the video length)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(round(t_seconds * fps)))))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("could not read that frame")
    return frame[:, :, ::-1].copy()


def margin_kmh(speed_kmh: float, method_band_kmh: float, distance_uncertainty_pct: float) -> float:
    """Approximate 95 % margin for one measurement: the method's validated band combined with
    the user's distance uncertainty (a distance off by p % shifts the speed by p %)."""
    dist_part = abs(speed_kmh) * distance_uncertainty_pct / 100.0
    return float(np.hypot(method_band_kmh, dist_part))


def draw_lines(img_rgb: np.ndarray, cfg: TrapConfig) -> np.ndarray:
    import cv2

    out = img_rgb.copy()
    h, w = out.shape[:2]
    for pos, col, lab in ((cfg.line_a, (40, 120, 255), "A"), (cfg.line_b, (255, 140, 0), "B")):
        if cfg.orientation == "horizontal":
            y = int(pos * h)
            cv2.line(out, (0, y), (w, y), col, max(2, h // 240))
            cv2.putText(out, f"line {lab}", (10, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.6, h / 900), col, 2)
        else:
            x = int(pos * w)
            cv2.line(out, (x, 0), (x, h), col, max(2, w // 240))
            cv2.putText(out, f"line {lab}", (x + 6, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.6, h / 900), col, 2)
    return out


# ----------------------------------------------------------------------------- detector
def load_detector(weights: Path | None = None, view: str = "road"):
    """Load YOLOv8n; downloads the official weights (~6 MB) into models/vision on first use.
    Ultralytics usage analytics are switched off."""
    os.environ.setdefault("YOLO_VERBOSE", "False")
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    weights = Path(weights) if weights else (AERIAL_WEIGHTS if view == "aerial" else WEIGHTS)
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(str(weights))
    return YOLO(str(weights))


def detector_available() -> bool:
    try:
        import cv2  # noqa: F401
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def track_video(path: str | Path, cfg: TrapConfig, model=None, progress=None) -> VideoResult:
    """Run detection + tracking and compute speeds. `progress(frac)` is an optional callback."""
    import cv2

    cfg.validate()
    model = model or load_detector(view=cfg.view)
    aerial = cfg.view == "aerial"
    classes = list(AERIAL_CLASSES) if aerial else list(VEHICLE_CLASSES)
    info = video_info(path)
    fps = info["fps"]
    if fps <= 0:
        raise ValueError("video has no frame-rate metadata; cannot compute speed")
    cap = cv2.VideoCapture(str(path))
    max_frames = int(cfg.max_seconds * fps)
    if info["frames"] > 0:
        max_frames = min(max_frames, info["frames"])
    tracks: dict[int, list[TrackPoint]] = {}
    f = 0
    processed = 0
    while f < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if f % cfg.frame_stride == 0:
            res = model.track(frame, persist=True, classes=classes,
                              conf=cfg.conf, imgsz=cfg.imgsz, tracker="bytetrack.yaml",
                              verbose=False)[0]
            b = res.obb if aerial else res.boxes
            if b is not None and b.id is not None:
                for xyxy, tid, c, cf in zip(b.xyxy.cpu().numpy(), b.id.cpu().numpy(),
                                            b.cls.cpu().numpy(), b.conf.cpu().numpy()):
                    tracks.setdefault(int(tid), []).append(
                        TrackPoint(f, *map(float, xyxy), int(c) + (AERIAL_OFFSET if aerial else 0),
                                   float(cf)))
            processed += 1
            if progress and max_frames:
                progress(min(1.0, f / max_frames))
        f += 1
    cap.release()
    # reset tracker state so the next video starts fresh
    try:
        model.predictor.trackers[0].reset()
    except Exception:
        pass
    df = speeds_from_tracks(tracks, cfg, fps, info["width"], info["height"],
                            smooth_window=cfg.smooth_window)
    return VideoResult(df, fps, info["width"], info["height"], processed, tracks)


def fill_short_gaps(pts: list[TrackPoint], stride: int = 1, max_gap: int = 3) -> list[TrackPoint]:
    """For DRAWING only: linearly interpolate boxes across gaps of <= max_gap processed frames
    (a detector miss on one frame would otherwise make the box flicker)."""
    out = []
    for a, b in zip(pts, pts[1:]):
        out.append(a)
        gap = (b.frame - a.frame) // stride
        if 1 < gap <= max_gap + 1:
            for k in range(1, gap):
                w = k / gap
                out.append(TrackPoint(a.frame + k * stride,
                                      *(av + w * (bv - av) for av, bv in
                                        zip((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2))),
                                      a.cls, min(a.conf, b.conf)))
    if pts:
        out.append(pts[-1])
    return out


def write_annotated_video(path: str | Path, result: VideoResult, cfg: TrapConfig,
                          out_path: str | Path) -> Path:
    """Re-read the video and draw boxes, IDs and measured speeds (H.264 mp4 for browsers)."""
    import cv2
    import imageio.v2 as imageio

    meas = result.measurements.set_index("vehicle_id")
    by_frame: dict[int, list[tuple[int, TrackPoint]]] = {}
    for tid, pts in result.tracks.items():
        for p in fill_short_gaps(sorted(pts, key=lambda q: q.frame), cfg.frame_stride):
            by_frame.setdefault(p.frame, []).append((tid, p))
    cap = cv2.VideoCapture(str(path))
    out_path = Path(out_path)
    fps_out = result.fps / cfg.frame_stride
    writer = imageio.get_writer(str(out_path), fps=fps_out, codec="libx264", quality=7,
                                pixelformat="yuv420p", macro_block_size=2)
    f = 0
    max_frames = int(cfg.max_seconds * result.fps)
    try:
        while f < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if f % cfg.frame_stride == 0:
                img = draw_lines(frame[:, :, ::-1], cfg)
                for tid, p in by_frame.get(f, []):
                    label = f"#{tid} {CLASS_NAMES.get(p.cls, '')}"
                    col = (200, 200, 200)
                    if tid in meas.index and meas.loc[tid, "status"] == "measured":
                        tb = max(meas.loc[tid, "t_line_A_s"], meas.loc[tid, "t_line_B_s"])
                        if f / result.fps >= tb:  # show speed once it has been measured
                            label += f" {meas.loc[tid, 'speed_kmh']:.0f} km/h"
                            col = (0, 200, 90)
                    h_img = img.shape[0]
                    thick = max(2, h_img // 360)
                    scale = max(0.6, h_img / 760)
                    cv2.rectangle(img, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), col, thick)
                    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                    ty = max(th + base + 4, int(p.y1) - 6)
                    cv2.rectangle(img, (int(p.x1), ty - th - base - 4), (int(p.x1) + tw + 10, ty + 2),
                                  (20, 28, 40), -1)
                    cv2.putText(img, label, (int(p.x1) + 5, ty - base + 1),
                                cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick)
                writer.append_data(np.ascontiguousarray(img))
            f += 1
    finally:
        cap.release()
        writer.close()
    result.annotated_path = out_path
    return out_path
