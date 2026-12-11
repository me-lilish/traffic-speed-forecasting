"""AI Video Speed Trap -- a focused dashboard: upload a road video, get every vehicle's speed.

Start:  double-click "start_speed_trap.bat"   (or: .\\.venv\\Scripts\\streamlit.exe run speed_app.py)

How it works: a pretrained detector (YOLOv8n) finds cars, motorcycles, buses and trucks in
each frame, a tracker (ByteTrack) follows each one, and its speed is the real distance
between two lines you draw divided by the time it takes to cross them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "outputs" / "speed_app"
SUMMARY = ROOT / "outputs" / "metrics" / "vs13_validation_summary.json"

# Demo videos (shown only if the file exists). "truth" = known true speeds for checking.
DEMOS = {
    "Real car, true speed 80 km/h (VS13 research dataset)": {
        "path": ROOT / "data/raw/vs13/CitroenC4Picasso/CitroenC4Picasso_80.MP4",
        "orientation": "horizontal", "a": 72, "b": 88, "distance": 17.26, "dist_unc": 2.0,
        "view": "road",
        "truth": "A speed meter in the car recorded 80 km/h. The 17.26 m distance was learned "
                 "from the dataset's other drives, never from this one.",
    },
    "Computer-made test, buses at exactly 36 and 54 km/h": {
        "path": ROOT / "outputs/video/synthetic_demo.mp4",
        "orientation": "horizontal", "a": 35, "b": 85, "distance": 20.0, "dist_unc": 0.0,
        "view": "road",
        "truth": "Bus moving down: exactly 36.0 km/h. Bus moving up: exactly 54.0 km/h.",
    },
    "Busy highway from above (stock video, true speeds unknown)": {
        "path": ROOT / "data/raw/stock/mixkit_52010_highway_aerial_720.mp4",
        "orientation": "vertical", "a": 10, "b": 35, "distance": 29.5, "dist_unc": 10.0,
        "view": "aerial",
        "truth": "No true speeds exist for this clip. The 29.5 m distance was estimated from the "
                 "standard US lane-marking pattern (10 ft dash + 30 ft gap = 12.19 m, about 132 "
                 "pixels here), so it is only about ±10 % sure. Lines sit left of the bridge, where "
                 "vehicles stay visible. Highway traffic is normally about 90–130 km/h; treat "
                 "results as a plausibility check. Aerial mode is NOT validated with true speeds.",
    },
}


# Track smoothing (moving average over N samples before timing). Chosen on the development
# car and kept only if it also improved the untouched hold-out car (reports/EXTERNAL_TESTS.md).
SMOOTH_WINDOW = 1


def method_band_kmh() -> float:
    """Validated 95 % band of the method (leave-one-out on real cars), with a safe fallback."""
    try:
        s = json.loads(SUMMARY.read_text(encoding="utf-8"))
        return float(s["leave_one_out_all_clips"]["approx_95pct_band_kmh"])
    except Exception:
        return 2.6


def add_margins(df: pd.DataFrame, band: float, dist_unc: float) -> pd.DataFrame:
    from src.vision.vehicle_speed import margin_kmh

    df = df.copy()
    df["margin_kmh"] = [margin_kmh(v, band, dist_unc) if pd.notna(v) else np.nan
                        for v in df.speed_kmh]
    return df


def results_table(df: pd.DataFrame, unit: str, limit: float | None) -> pd.DataFrame:
    """User-facing table in the chosen unit."""
    f = 1.0 if unit == "km/h" else 1 / 1.609344
    out = pd.DataFrame({
        "Vehicle": [f"#{i}" for i in df.vehicle_id],
        "Type": df.type,
        f"Speed ({unit})": (df.speed_kmh * f).round(1),
        f"± margin ({unit})": (df.margin_kmh * f).round(1),
        "Direction": df.direction.map({"A->B": "A → B", "B->A": "B → A"}),
        "Seconds between lines": df.travel_time_s.round(2),
        "Status": df.status.replace({"measured": "measured",
                                     "did not cross both lines": "did not cross both lines"}),
    })
    if limit:
        out["Over limit?"] = np.where(out[f"Speed ({unit})"] > limit, "YES", "no")
        out.loc[out[f"Speed ({unit})"].isna(), "Over limit?"] = ""
    return out


# ============================================================================ UI
def main():  # pragma: no cover - exercised through streamlit
    import plotly.graph_objects as go
    import streamlit as st

    from src.vision.vehicle_speed import (TrapConfig, detector_available, dominant_motion,
                                          draw_lines, get_frame, load_detector, track_video,
                                          video_info, write_annotated_video)

    st.set_page_config(page_title="AI Video Speed Trap", layout="wide")
    st.markdown("""<style>
      .block-container {padding-top: 1.4rem; max-width: 1300px;}
      .hero {background:#0E1A2B; color:#F5F2EA; border-radius:14px; padding:1.3rem 1.6rem; margin-bottom:1rem;}
      .hero h1 {color:#F5F2EA; font-size:2.1rem; margin:0 0 .3rem 0;}
      .hero p {color:#B8C4D6; margin:0; font-size:1.02rem;}
      .stepnum {display:inline-block; background:#F2A33A; color:#0E1A2B; border-radius:50%;
                width:1.9rem; height:1.9rem; text-align:center; line-height:1.9rem; font-weight:700; margin-right:.5rem;}
      .note {background:#f3f1ec; border-left:4px solid #8a6d3b; padding:.55rem .9rem; border-radius:4px; font-size:.92rem;}
      div[data-testid="stMetricValue"] {font-size: 1.7rem;}
    </style>""", unsafe_allow_html=True)

    band = method_band_kmh()
    st.markdown(f"""<div class="hero"><h1>AI Video Speed Trap</h1>
      <p>Upload a road video, draw two lines a known distance apart, and the AI measures every
      vehicle's speed. Tested on real cars with a speed meter: about ±1 km/h average error,
      95 % of measurements within ±{band:.1f} km/h (daylight, fixed camera).</p></div>""",
                unsafe_allow_html=True)

    if not detector_available():
        st.error("The video packages are missing. Run setup.ps1 first.")
        st.stop()

    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "uploads").mkdir(exist_ok=True)

    # ---------------------------------------------------------------- step 1: video
    st.markdown('<span class="stepnum">1</span>**Choose a video**', unsafe_allow_html=True)
    tab_up, tab_demo = st.tabs(["Upload your own video", "Try a demo video"])
    with tab_up:
        up = st.file_uploader("Road video from a camera that does not move (mp4, mov, avi, mkv)",
                              type=["mp4", "mov", "avi", "mkv"])
        if up is not None:
            data = up.getvalue()
            p = WORK / "uploads" / (hashlib.sha1(data).hexdigest()[:12] + Path(up.name).suffix.lower())
            if not p.exists():
                p.write_bytes(data)
            if st.session_state.get("video") != str(p):
                st.session_state.update(video=str(p), demo=None, result=None)
    with tab_demo:
        avail = {k: v for k, v in DEMOS.items() if v["path"].exists()}
        if not avail:
            st.info("No demo videos found on this computer.")
        for name, d in avail.items():
            if st.button(name, use_container_width=True):
                st.session_state.update(video=str(d["path"]), demo=name, result=None,
                                        orient=d["orientation"], la=d["a"], lb=d["b"],
                                        dist=d["distance"], dunc=d["dist_unc"], view=d["view"])
    path = st.session_state.get("video")
    if not path:
        st.markdown('<div class="note">Upload a video above, or open the <b>Try a demo video</b> '
                    'tab and pick one to see it work.</div>', unsafe_allow_html=True)
        st.stop()
    try:
        info = video_info(path)
    except Exception as ex:
        st.error(f"Cannot read this video: {ex}")
        st.stop()
    demo = st.session_state.get("demo")
    st.caption(f"Video: {Path(path).name} · {info['width']}×{info['height']} · "
               f"{info['fps']:.1f} frames/s · {(info['duration_s'] or 0):.1f} s"
               + (f" · demo: {demo}" if demo else ""))

    # ---------------------------------------------------------------- step 2: lines
    st.markdown('<span class="stepnum">2</span>**Draw the two lines and enter the real distance**',
                unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with right:
        view_label = st.radio(
            "Where is the camera?",
            ["Beside or above the road (normal)", "Drone looking straight down (experimental)"],
            index=0 if st.session_state.get("view", "road") == "road" else 1,
            help="Drone mode uses a detector trained on aerial images. It is NOT validated with "
                 "true speeds yet.")
        view = "road" if view_label.startswith("Beside") else "aerial"
        orient_label = st.radio(
            "Which way do the vehicles move in the picture?",
            ["Up / down (lines go across, left to right)", "Left / right (lines go up and down)"],
            index=0 if st.session_state.get("orient", "horizontal") == "horizontal" else 1)
        orientation = "horizontal" if orient_label.startswith("Up") else "vertical"
        la = st.slider("Line A position (% of the picture)", 5, 95, int(st.session_state.get("la", 35)))
        lb = st.slider("Line B position (% of the picture)", 5, 95, int(st.session_state.get("lb", 85)))
        dist = st.number_input("Real distance between the lines on the road (metres)",
                               min_value=1.0, max_value=1000.0, step=0.5,
                               value=float(st.session_state.get("dist", 20.0)))
        dunc = st.slider("How sure are you of that distance? (± %)", 0.0, 30.0,
                         float(st.session_state.get("dunc", 5.0)), 0.5,
                         help="A distance that is 5 % off makes every speed 5 % off. "
                              "This widens the ± margin shown for each vehicle.")
        st.caption("Tip: put both lines on the road surface, where vehicles are clearly visible, "
                   "and measure the distance along the road (tape, map, or lane-marking spacing).")
    with left:
        dur = float(info["duration_s"] or 1.0)
        t_prev = st.slider("Preview moment (seconds) — slide to find a frame with vehicles",
                           0.0, max(0.0, round(dur - 0.05, 2)), 0.0, 0.1)
        try:
            cfg_prev = TrapConfig(la / 100, lb / 100, dist, orientation)
            cfg_prev.validate()
            st.image(draw_lines(get_frame(path, t_prev), cfg_prev), use_container_width=True)
        except ValueError as ex:
            st.error(str(ex))
            st.stop()

    # ---------------------------------------------------------------- step 3: options + run
    st.markdown('<span class="stepnum">3</span>**Measure**', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    unit = c1.radio("Units", ["km/h", "mph"], horizontal=True)
    limit = c2.number_input(f"Speed limit to check ({unit}, 0 = off)", 0.0, 300.0, 0.0, 5.0)
    with c3:
        stride = st.selectbox("Speed / precision", [1, 2, 3], index=0,
                              format_func=lambda k: {1: "Every frame (most precise)",
                                                     2: "Every 2nd frame (faster)",
                                                     3: "Every 3rd frame (fastest)"}[k])
    max_s = c4.number_input("Analyse at most (seconds)", 5.0, 600.0, min(120.0, max(5.0, dur)), 5.0)
    with st.expander("Advanced"):
        conf = st.slider("Detector confidence threshold", 0.10, 0.90, 0.25, 0.05,
                         help="Lower finds more (also more false boxes); higher is stricter.")
        small = st.checkbox("Look for small / distant vehicles (slower)", value=(view == "aerial"),
                            help="Runs the detector at full 1280-pixel resolution.")

    cfg = TrapConfig(la / 100, lb / 100, float(dist), orientation, float(conf), int(stride),
                     float(max_s), imgsz=1280 if small else 640, smooth_window=SMOOTH_WINDOW,
                     view=view)
    run_key = json.dumps([path, la, lb, dist, orientation, conf, stride, max_s, small, view])

    @st.cache_resource(show_spinner="Loading the AI detector ...")
    def _detector(kind):
        return load_detector(view=kind)

    if st.button("Measure vehicle speeds", type="primary", use_container_width=True):
        bar = st.progress(0.0, text="Finding and following vehicles ...")
        res = track_video(path, cfg, _detector(view), progress=lambda f: bar.progress(
            f, text=f"Finding and following vehicles ... {f * 100:.0f} %"))
        bar.progress(1.0, text="Drawing the result video ...")
        out = WORK / f"annotated_{Path(path).stem}_{hashlib.md5(run_key.encode()).hexdigest()[:8]}.mp4"
        write_annotated_video(path, res, cfg, out)
        bar.empty()
        st.session_state["result"] = {"key": run_key, "df": res.measurements, "video": str(out),
                                      "motion": dominant_motion(res.tracks)}

    r = st.session_state.get("result")
    if not r or r["key"] != run_key:
        if r:
            st.caption("Settings changed — press the button again to re-measure.")
        st.stop()

    # ---------------------------------------------------------------- results
    df = add_margins(r["df"], band, dunc)
    ok = df[df.status == "measured"]
    f = 1.0 if unit == "km/h" else 1 / 1.609344
    st.markdown("### Results")
    m = st.columns(5)
    m[0].metric("Vehicles found", len(df))
    m[1].metric("Speeds measured", len(ok))
    m[2].metric(f"Median speed", f"{ok.speed_kmh.median() * f:.1f} {unit}" if len(ok) else "–")
    m[3].metric("Fastest", f"{ok.speed_kmh.max() * f:.1f} {unit}" if len(ok) else "–")
    m[4].metric("Over the limit", int((ok.speed_kmh * f > limit).sum()) if limit else "–")

    if demo:
        st.info("Known answer for this demo: " + DEMOS[demo]["truth"])
    mo = r["motion"]
    if mo.get("suggested") and mo["suggested"] != orientation and len(ok) == 0:
        st.warning("Vehicles seem to move " + ("up / down" if mo["suggested"] == "horizontal"
                   else "left / right") + " in this video, but your lines are set the other way. "
                   "Change the direction in step 2 and measure again.")
    elif len(df) and not len(ok):
        st.warning("Vehicles were found but none crossed both lines. Move the lines to where "
                   "vehicles pass, or analyse more seconds.")
    elif not len(df):
        st.warning("No vehicles were found. Try a lower confidence threshold (Advanced), a "
                   "clearer daytime video, or a closer camera.")

    vcol, tcol = st.columns([3, 2])
    with vcol:
        st.video(r["video"])
        st.download_button("Download the annotated video", Path(r["video"]).read_bytes(),
                           "speed_trap_result.mp4", "video/mp4")
    with tcol:
        if len(ok):
            fig = go.Figure(go.Bar(
                x=[f"#{i}" for i in ok.vehicle_id], y=ok.speed_kmh * f,
                error_y=dict(type="data", array=ok.margin_kmh * f, visible=True),
                marker_color=["#b03a2e" if (limit and v * f > limit) else "#F2A33A"
                              for v in ok.speed_kmh]))
            if limit:
                fig.add_hline(y=limit, line_dash="dash", line_color="#b03a2e",
                              annotation_text=f"limit {limit:g} {unit}")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                              template="simple_white", yaxis_title=unit,
                              title="Speed of each vehicle (bars show the ± margin)")
            st.plotly_chart(fig, use_container_width=True)
        st.caption(f"± margin = about 95 % range: the method's ±{band:.1f} km/h from real-car tests, "
                   f"combined with your ±{dunc:g} % distance uncertainty.")

    table = results_table(df, unit, limit or None)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download the table (CSV)", table.to_csv(index=False),
                       "vehicle_speeds.csv", "text/csv")
    with st.expander("How accurate is this, honestly?"):
        st.markdown(
            f"- On **23 real drives** (one car, daylight, speed meter as the truth) the average "
            f"error was **about 1 km/h** and every drive was within ±3 km/h; 95 % band "
            f"±{band:.1f} km/h. See `reports/EXTERNAL_TESTS.md`.\n"
            "- The **distance you enter** matters most: 5 % wrong distance = 5 % wrong speed.\n"
            "- Not tested yet: night, rain, heavy traffic where vehicles hide each other, "
            "moving cameras. Not a certified device for enforcement.")


if __name__ == "__main__":
    main()
