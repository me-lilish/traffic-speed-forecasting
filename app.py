"""Streamlit dashboard -- loads SAVED artifacts only (no training on refresh).

Run:  .\\.venv\\Scripts\\streamlit.exe run app.py

All forecasts shown are HISTORICAL BENCHMARK predictions on the held-out test period of
PEMS04 (Caltrans PeMS data, re-packaged for STSGCN). They are not live
predictions and say nothing about other road networks without validation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BANNER = ("Historical benchmark on PEMS04 test data (not live traffic). "
          "Predictions come from saved models evaluated once on the held-out test period.")
MODEL_LABELS = {"persistence": "Persistence", "moving_average": "Moving average (1 h)",
                "ridge": "Ridge", "hgb": "HistGradientBoosting",
                "hgb_nospatial": "HGB without spatial feature", "gru": "GRU (torch CPU)"}
COLORS = {"persistence": "#8c8c8c", "moving_average": "#b5a642", "ridge": "#3b6ea5",
          "hgb": "#b03a2e", "hgb_nospatial": "#e39b8f", "gru": "#2e7d4f", "actual": "#111111"}


def mode_paths(mode: str) -> dict[str, Path]:
    sfx = "_quickdev" if mode == "QUICK-DEV" else ""
    return {"processed": ROOT / f"data/processed{sfx}", "metrics": ROOT / f"outputs/metrics{sfx}",
            "predictions": ROOT / f"outputs/predictions{sfx}", "figures": ROOT / f"outputs/figures{sfx}"}


def available_modes() -> list[str]:
    modes = []
    for m in ("FINAL", "QUICK-DEV"):
        p = mode_paths(m)
        if (p["predictions"] / "test_predictions.npz").exists() and (p["processed"] / "prep_meta.json").exists():
            modes.append(m)
    return modes


def load_artifacts(mode: str) -> dict:
    """Read every artifact the dashboard needs. Raises FileNotFoundError if missing."""
    p = mode_paths(mode)
    art = {"mode": mode}
    art["meta"] = json.loads((p["processed"] / "prep_meta.json").read_text(encoding="utf-8"))
    # Loaded fully (62 MB) rather than memory-mapped: a memory map locks the file on Windows,
    # which blocks `run_pipeline.py --clean` and the tests while the dashboard is open.
    art["x"] = np.load(p["processed"] / "x_clean.npy")
    art["test_metrics"] = pd.read_csv(p["metrics"] / "test_metrics.csv")
    art["val_metrics"] = pd.read_csv(p["metrics"] / "val_metrics.csv")
    art["conditions"] = pd.read_csv(p["metrics"] / "test_condition_breakdown.csv")
    art["per_sensor"] = pd.read_csv(p["metrics"] / "test_per_sensor_mae.csv")
    art["selection"] = json.loads((p["metrics"] / "model_selection.json").read_text(encoding="utf-8"))
    z = np.load(p["predictions"] / "test_predictions.npz")
    art["pred"] = {k[5:]: z[k] for k in z.files if k.startswith("pred_")}
    art["times"], art["y"], art["mask"] = z["times"], z["y"], z["mask"]
    art["horizons"] = [int(h) for h in z["horizons"]]
    ds = ROOT / "outputs/metrics/dataset_summary.json"
    art["summary"] = json.loads(ds.read_text(encoding="utf-8")) if ds.exists() else {}
    ep = ROOT / "data/raw/PEMS04/PEMS04_edges.parquet"
    art["edges"] = pd.read_parquet(ep) if ep.exists() else None
    return art


def forecast_example(art: dict, sensor: int, t_index: int, horizon_steps: int) -> dict:
    """History, actual future and every model's saved prediction for one test window."""
    t = int(art["times"][t_index])
    L = art["meta"]["lookback"]
    j = art["horizons"].index(horizon_steps)
    hist_t = np.arange(max(0, t - 3 * L + 1), t + 1)
    fut_t = np.arange(t + 1, min(t + max(art["horizons"]) + 1, art["x"].shape[0]))
    return {
        "t": t, "target_t": t + horizon_steps,
        "hist_t": hist_t, "hist_speed": np.asarray(art["x"][hist_t, sensor, 0]),
        "fut_t": fut_t, "fut_speed": np.asarray(art["x"][fut_t, sensor, 0]),
        "actual": float(art["y"][t_index, sensor, j]),
        "valid": bool(art["mask"][t_index, sensor, j]),
        "preds": {m: float(v[t_index, sensor, j]) for m, v in art["pred"].items()},
        "all_h_preds": {m: v[t_index, sensor, :].astype(float) for m, v in art["pred"].items()},
    }


WINDOW_COLUMNS = ["speed (mph)", "flow (veh / 5 min)", "occupancy (0-1)"]


def window_frame(window: np.ndarray) -> pd.DataFrame:
    """(12, 3) array -> editable table with a 'minutes before last reading' index."""
    df = pd.DataFrame(np.asarray(window, dtype=float).round(4), columns=WINDOW_COLUMNS)
    df.insert(0, "minutes", [-5 * (11 - i) for i in range(12)])
    return df


def frame_to_window(df: pd.DataFrame) -> np.ndarray:
    return df[WINDOW_COLUMNS].to_numpy(dtype=float)


def parse_window_csv(file) -> np.ndarray:
    """CSV with 12 rows (oldest first) and columns speed, flow, occupancy (any extra ignored)."""
    df = pd.read_csv(file)
    cols = {c.lower().strip(): c for c in df.columns}
    need = ["speed", "flow", "occupancy"]
    missing = [n for n in need if n not in cols]
    if missing:
        raise ValueError(f"CSV needs columns speed, flow, occupancy; missing {missing}")
    w = df[[cols[n] for n in need]].to_numpy(dtype=float)
    if w.shape[0] != 12:
        raise ValueError(f"CSV needs exactly 12 rows (one hour of 5-min readings), got {w.shape[0]}")
    return w


def graph_layout(edges: pd.DataFrame, n: int, seed: int = 42):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_weighted_edges_from(zip(edges.from_id, edges.to_id, edges.cost))
    return G, nx.spring_layout(G, seed=seed, k=0.08, iterations=200)


# ============================================================================ UI
def main():  # pragma: no cover - exercised through streamlit
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="PEMS04 Speed Forecasting", layout="wide")
    st.markdown("""<style>
      .block-container {padding-top: 1.6rem; max-width: 1350px;}
      .bench {background:#f3f1ec; border-left:4px solid #8a6d3b; padding:.55rem .9rem;
              border-radius:4px; font-size:.9rem; color:#4a4a4a; margin-bottom:.8rem;}
      div[data-testid="stMetricValue"] {font-size: 1.5rem;}
    </style>""", unsafe_allow_html=True)

    modes = available_modes()
    if not modes:
        st.error("No saved artifacts found. Run `.\\.venv\\Scripts\\python.exe run_pipeline.py` first.")
        st.stop()

    st.sidebar.title("Traffic speed forecasting")
    mode = st.sidebar.selectbox("Result set", modes, help="QUICK-DEV results are a small "
                                "smoke-test run and are NOT the final results.")
    page = st.sidebar.radio("Page", ["Overview", "Traffic Explorer", "Forecasting",
                                     "Model Evaluation", "Network View",
                                     "Your Own Data", "Video Speed"])
    st.sidebar.caption("Data: PEMS04 via Hugging Face Davidham3/pems-stsgcn; originally "
                       "Caltrans PeMS. Historical benchmark only.")

    @st.cache_resource(show_spinner="Loading saved artifacts ...")
    def _load(m):
        return load_artifacts(m)

    art = _load(mode)
    meta = art["meta"]
    H = art["horizons"]
    N, T = meta["N"], meta["T"]
    banner = BANNER if mode == "FINAL" else "QUICK-DEV RESULTS (reduced data, not final). " + BANNER
    if page == "Your Own Data":
        banner = ("Forecasts from YOUR input using the models trained on PEMS04. They are only as "
                  "valid as that resemblance: a freeway detector similar to PEMS04 sensors.")
    elif page == "Video Speed":
        banner = ("Per-vehicle speed from video with a pretrained car detector (YOLOv8n) and two "
                  "measurement lines. Independent of the PEMS04 forecasting models; accuracy "
                  "depends on the line distance you enter.")
    st.markdown(f"<div class='bench'>{banner}</div>", unsafe_allow_html=True)
    models = list(art["pred"])

    def fig_style(fig, h=380):
        fig.update_layout(height=h, margin=dict(l=10, r=10, t=70, b=10), template="simple_white",
                          legend=dict(orientation="h", y=-0.2), font=dict(size=12),
                          title=dict(font=dict(size=14), y=0.98, yanchor="top"),
                          modebar=dict(orientation="v"))
        return fig

    # ------------------------------------------------------------------ Overview
    if page == "Overview":
        st.header("Overview")
        st.write("Forecast **future speed** of freeway detectors 5, 15, 30 and 60 minutes ahead, "
                 "using the previous hour (12 x 5-min steps) of speed, flow and occupancy of each "
                 "sensor. Models are compared with a persistence baseline on a chronologically "
                 "held-out test period.")
        c = st.columns(5)
        c[0].metric("Time steps", f"{T:,}")
        c[1].metric("Sensors", N)
        c[2].metric("Interval", "5 min")
        c[3].metric("Span", f"{T / 288:.0f} x 24 h")
        c[4].metric("Edges", len(art["edges"]) if art["edges"] is not None else "n/a")
        b = meta["boundaries"]
        st.subheader("Chronological split (raw time axis, before windowing)")
        st.table(pd.DataFrame({
            "split": ["train", "val", "test"],
            "raw steps": [f"{b[k][0]} - {b[k][1] - 1}" for k in ("train", "val", "test")],
            "prediction times": [meta["window_accounting"][k]["prediction_times"] for k in ("train", "val", "test")],
            "windows (x sensors)": [f"{meta['windows_per_split'][k]:,}" for k in ("train", "val", "test")],
        }))
        st.subheader("Test MAE (mph) by model and horizon")
        tm = art["test_metrics"]
        piv = tm.pivot(index="model", columns="minutes", values="MAE")
        piv.index = [MODEL_LABELS.get(i, i) for i in piv.index]
        piv.columns = [f"{c} min" for c in piv.columns]
        st.dataframe(piv.style.format("{:.3f}").highlight_min(axis=0, color="#d9ead3"),
                     use_container_width=True)
        sel = art["selection"].get("selected_by_val_MAE", {})
        st.caption("Model selected on validation MAE per horizon: " + ", ".join(
            f"{5 * int(h)} min -> {MODEL_LABELS.get(m, m)}" for h, m in sel.items()))
        st.caption("Calendar dates are not part of the files and are not shown; time is a step index.")

    # ------------------------------------------------------------------ Explorer
    elif page == "Traffic Explorer":
        st.header("Traffic Explorer")
        c1, c2 = st.columns([1, 3])
        sensor = c1.number_input("Sensor index", 0, N - 1, 0)
        rng_ = c2.slider("Time-step range", 0, T - 1, (max(0, T - 2016), T - 1), step=12)
        tt = np.arange(rng_[0], rng_[1] + 1)
        names = meta["channels"]
        b = meta["boundaries"]
        for i, ch in enumerate(names):
            fig = go.Figure(go.Scattergl(x=tt, y=np.asarray(art["x"][tt, sensor, i]), mode="lines",
                                         line=dict(width=1, color="#3b6ea5"), name=ch))
            for k, lab in (("val", "val start"), ("test", "test start")):
                if rng_[0] <= b[k][0] <= rng_[1]:
                    fig.add_vline(x=b[k][0], line_dash="dash", line_color="#b03a2e",
                                  annotation_text=lab)
            fig.update_layout(title=f"{ch} (sensor {sensor})", xaxis_title="time step (5 min)")
            st.plotly_chart(fig_style(fig, 260), use_container_width=True)
        st.caption("Values after cleaning (invalid values forward-filled for model inputs; "
                   "see DATASET_ANALYSIS.md).")

    # ------------------------------------------------------------------ Forecasting
    elif page == "Forecasting":
        st.header("Forecasting (historical test examples)")
        c1, c2, c3 = st.columns([1, 1, 2])
        sensor = c1.number_input("Sensor index", 0, N - 1, 0)
        hmin = c2.selectbox("Horizon", [5 * h for h in H], index=len(H) - 1)
        h = hmin // 5
        times = art["times"]
        ti = c3.slider("Test window (prediction time t)", int(times[0]), int(times[-1]),
                       int(times[len(times) // 2]))
        ti_idx = int(np.searchsorted(times, ti))
        ex = forecast_example(art, int(sensor), ti_idx, h)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ex["hist_t"], y=ex["hist_speed"], name="observed history",
                                 line=dict(color=COLORS["actual"], width=2)))
        fig.add_trace(go.Scatter(x=ex["fut_t"], y=ex["fut_speed"], name="actual future",
                                 line=dict(color=COLORS["actual"], dash="dot")))
        for m, v in ex["all_h_preds"].items():
            fig.add_trace(go.Scatter(x=[ex["t"] + k for k in H], y=v, mode="lines+markers",
                                     name=MODEL_LABELS.get(m, m), line=dict(color=COLORS.get(m))))
        fig.add_vline(x=ex["t"], line_dash="dash", line_color="#888",
                      annotation_text="prediction time t")
        fig.add_vline(x=ex["target_t"], line_dash="dot", line_color="#b03a2e",
                      annotation_text=f"t+{hmin} min")
        fig.update_layout(title=f"Sensor {sensor}: speed history, actual future and saved "
                                f"predictions", xaxis_title="time step", yaxis_title="speed")
        st.plotly_chart(fig_style(fig, 440), use_container_width=True)
        rows = [{"model": MODEL_LABELS.get(m, m), "prediction": p, "actual": ex["actual"],
                 "abs error": abs(p - ex["actual"])} for m, p in ex["preds"].items()]
        st.dataframe(pd.DataFrame(rows).style.format(
            {"prediction": "{:.2f}", "actual": "{:.2f}", "abs error": "{:.2f}"}),
            use_container_width=True, hide_index=True)
        if not ex["valid"]:
            st.warning("The actual target value at this point was flagged invalid in the raw data "
                       "and is excluded from all metrics.")

    # ------------------------------------------------------------------ Evaluation
    elif page == "Model Evaluation":
        st.header("Model Evaluation (test split, evaluated once)")
        tm = art["test_metrics"].copy()
        met = st.radio("Metric", ["MAE", "RMSE", "R2", "MAPE", "WAPE"], horizontal=True)
        fig = go.Figure()
        for m, g in tm.groupby("model"):
            g = g.sort_values("minutes")
            fig.add_trace(go.Scatter(x=g.minutes, y=g[met], mode="lines+markers",
                                     name=MODEL_LABELS.get(m, m), line=dict(color=COLORS.get(m))))
        fig.update_layout(xaxis_title="horizon (minutes)", yaxis_title=met,
                          title=f"Test {met} by horizon")
        st.plotly_chart(fig_style(fig), use_container_width=True)
        show = tm[["model", "minutes", "MAE", "RMSE", "R2", "MAPE", "WAPE",
                   "MAE_vs_persistence_pct", "val_selected"]].copy()
        show["model"] = show.model.map(lambda m: MODEL_LABELS.get(m, m))
        st.dataframe(show.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.4f}",
                                        "MAPE": "{:.2f}", "WAPE": "{:.2f}",
                                        "MAE_vs_persistence_pct": "{:+.1f}%"}),
                     use_container_width=True, hide_index=True)
        st.caption("MAE_vs_persistence_pct < 0 means lower error than persistence. "
                   "MAPE excludes actual speeds < 5 mph (see report).")

        c1, c2 = st.columns(2)
        hmin = c1.selectbox("Horizon for scatter / errors", [5 * h for h in H], index=len(H) - 1)
        j = H.index(hmin // 5)
        msel = c2.selectbox("Model", models, index=models.index("hgb") if "hgb" in models else 0,
                            format_func=lambda m: MODEL_LABELS.get(m, m))
        y = art["y"][:, :, j].ravel()
        mk = art["mask"][:, :, j].ravel()
        p = art["pred"][msel][:, :, j].ravel()
        rs = np.random.default_rng(0).choice(np.where(mk)[0], size=min(15000, int(mk.sum())), replace=False)
        c1, c2 = st.columns(2)
        f1 = go.Figure(go.Scattergl(x=y[rs], y=p[rs], mode="markers",
                                    marker=dict(size=3, opacity=0.25, color=COLORS.get(msel))))
        f1.add_trace(go.Scatter(x=[0, 80], y=[0, 80], mode="lines", line=dict(color="#333", dash="dash"),
                                showlegend=False))
        f1.update_layout(title=f"Actual vs predicted ({hmin} min, 15k random test points)",
                         xaxis_title="actual speed", yaxis_title="predicted speed", showlegend=False)
        c1.plotly_chart(fig_style(f1), use_container_width=True)
        f2 = go.Figure()
        for m in [msel, "persistence"]:
            r = art["pred"][m][:, :, j].ravel()[mk] - y[mk]
            f2.add_trace(go.Histogram(x=np.clip(r, -25, 25), nbinsx=100, name=MODEL_LABELS.get(m, m),
                                      opacity=0.6, marker_color=COLORS.get(m), histnorm="probability"))
        f2.update_layout(barmode="overlay", title="Residual distribution (clipped to +-25)",
                         xaxis_title="prediction - actual", yaxis=dict(type="log", dtick=1),
                         yaxis_title="share of points (log)")
        c2.plotly_chart(fig_style(f2), use_container_width=True)

        st.subheader("Error by traffic condition")
        cd = art["conditions"]
        cd = cd[cd.horizon == hmin // 5]
        f3 = go.Figure()
        for m, g in cd.groupby("model"):
            f3.add_trace(go.Bar(x=g.condition, y=g.MAE, name=MODEL_LABELS.get(m, m),
                                marker_color=COLORS.get(m)))
        f3.update_layout(barmode="group", yaxis_title="MAE", title=f"Test MAE by condition ({hmin} min)")
        st.plotly_chart(fig_style(f3), use_container_width=True)
        n_by = cd.groupby("condition").n.first()
        st.caption("Condition at prediction time: congested = speed < 50 mph, free-flow otherwise; "
                   "'transition' = |speed(t+h) - speed(t)| >= 10 mph (uses the future label; "
                   "diagnostic grouping only). Counts: " + ", ".join(f"{k}: {v:,}" for k, v in n_by.items()))

        st.subheader("Per-sensor error")
        ps = art["per_sensor"]
        ps = ps[ps.horizon == hmin // 5].pivot(index="sensor", columns="model", values="MAE")
        if "persistence" in ps and msel in ps:
            gain = ps["persistence"] - ps[msel]
            f4 = go.Figure(go.Histogram(x=gain, nbinsx=60, marker_color=COLORS.get(msel)))
            f4.add_vline(x=0, line_color="#333")
            f4.update_layout(title=f"{MODEL_LABELS.get(msel, msel)}: per-sensor MAE gain over "
                                   f"persistence (>0 = better), {hmin} min",
                             xaxis_title="MAE(persistence) - MAE(model)")
            st.plotly_chart(fig_style(f4, 320), use_container_width=True)
            st.caption(f"Model better than persistence on {(gain > 0).sum()} of {gain.notna().sum()} sensors.")
            st.caption(f"10 sensors with the highest {MODEL_LABELS.get(msel, msel)} test MAE "
                       f"({hmin} min), all models shown:")
            worst = ps.sort_values(msel, ascending=False).head(10)
            st.dataframe(worst.style.format("{:.3f}"), use_container_width=True)

    # ------------------------------------------------------------------ Network
    elif page == "Network View":
        st.header("Network View")
        e = art["edges"]
        if e is None:
            st.info("Edge file not found.")
            st.stop()
        st.write("Sensor connectivity from `PEMS04_edges.parquet` (edge cost = road distance in "
                 "metres, per the dataset card). **No coordinates are available for PEMS04**, so "
                 "node positions below come from a force-directed layout and are NOT geographic.")
        colour_by = st.selectbox("Colour sensors by", ["mean speed (all steps)",
                                                       "test MAE of HGB at 60 min (if available)"])
        G, pos = graph_layout(e[(e.from_id < N) & (e.to_id < N)], N)
        if colour_by.startswith("test") and "hgb" in art["pred"]:
            ps = art["per_sensor"]
            val = ps[(ps.model == "hgb") & (ps.horizon == max(H))].set_index("sensor").MAE.reindex(range(N)).to_numpy()
            ctitle = "MAE"
        else:
            val = np.asarray(art["x"][:, :, 0]).mean(0)
            ctitle = "mean speed"
        ex, ey = [], []
        for a, b2 in G.edges():
            ex += [pos[a][0], pos[b2][0], None]
            ey += [pos[a][1], pos[b2][1], None]
        fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#c8c8c8", width=1),
                                   hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[pos[i][0] for i in range(N)], y=[pos[i][1] for i in range(N)], mode="markers",
            marker=dict(size=8, color=val, colorscale="Viridis", showscale=True,
                        colorbar=dict(title=ctitle)),
            text=[f"sensor {i}<br>{ctitle}: {val[i]:.2f}<br>degree {G.degree(i)}" for i in range(N)],
            hoverinfo="text", showlegend=False))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        st.plotly_chart(fig_style(fig, 650), use_container_width=True)
        gv = meta.get("graph_validation", {})
        st.caption(f"Edges: {len(e)}; connected components: "
                   f"{art['summary'].get('edges', {}).get('connected_components', 'n/a')}. "
                   f"Median speed correlation of connected sensors {gv.get('median_corr_connected', float('nan')):.2f} "
                   f"vs random pairs {gv.get('median_corr_random_pairs', float('nan')):.2f} (train period).")

    # ------------------------------------------------------------------ Your Own Data
    elif page == "Your Own Data":
        from src.models.custom_input import (SKIPPED_MODELS, forecast_from_window,
                                             load_custom_artifacts, out_of_training_range,
                                             validate_window)
        from src.utils.config import load_config

        st.header("Your Own Data: forecast future speed from one hour of readings")
        st.write("Enter 12 consecutive 5-minute readings (oldest first, the last row is 'now') "
                 "of **speed**, **flow** (vehicles per 5 min, all lanes) and **occupancy** "
                 "(fraction of time the detector is covered, 0-1). The trained models then "
                 "predict the speed 5, 15, 30 and 60 minutes later.")

        @st.cache_resource(show_spinner="Loading trained models ...")
        def _custom_art(m):
            return load_custom_artifacts(load_config(quick_dev=(m == "QUICK-DEV")))

        cart = _custom_art(mode)
        src_choice = st.radio("Start from", ["A real test-period example (editable)",
                                             "Upload a CSV"], horizontal=True)
        actual_future = None
        if src_choice.startswith("A real"):
            c1, c2 = st.columns(2)
            ex_sensor = int(c1.number_input("Example sensor", 0, N - 1, 27))
            times = art["times"]
            ex_t = int(c2.slider("Example prediction time t (test period)", int(times[0]),
                                 int(times[-1]), 16905))
            base_window = np.asarray(art["x"][ex_t - 11:ex_t + 1, ex_sensor, :])
            default_day, default_step = (ex_t // 288) % 7, ex_t % 288
            ti = int(np.searchsorted(times, ex_t))
            actual_future = art["y"][ti, ex_sensor, :]
            key = f"ed_{ex_sensor}_{ex_t}"
        else:
            up = st.file_uploader("CSV: 12 rows, columns speed, flow, occupancy (oldest first)",
                                  type=["csv"])
            tmpl = window_frame(np.asarray(art["x"][16894:16906, 27, :]))
            tmpl_csv = tmpl.rename(columns=dict(zip(WINDOW_COLUMNS, ["speed", "flow", "occupancy"])))
            st.download_button("Download a template CSV", tmpl_csv.drop(columns="minutes")
                               .to_csv(index=False), "speed_window_template.csv", "text/csv")
            if up is None:
                st.info("Upload a CSV to continue (or use the template).")
                st.stop()
            try:
                base_window = parse_window_csv(up)
            except Exception as ex:
                st.error(str(ex))
                st.stop()
            default_day, default_step = 0, 96
            key = f"ed_upload_{up.name}"
        edited = st.data_editor(window_frame(base_window), key=key, hide_index=True,
                                disabled=["minutes"], use_container_width=True)
        window = frame_to_window(edited)
        if not np.allclose(window, base_window, atol=1e-4):
            actual_future = None  # user changed the data: no ground truth any more

        c1, c2, c3 = st.columns(3)
        sensor = int(c1.number_input("Which PEMS04 sensor is this? (models use sensor identity)",
                                     0, N - 1, int(ex_sensor) if src_choice.startswith("A real") else 0))
        day = int(c2.number_input("Day in 7-day cycle (0-6)", 0, 6, int(default_day),
                                  help="Position in the weekly cycle of the PEMS04 data. Weekday "
                                       "names are not documented in the dataset."))
        step = int(c3.number_input("Step in 288-step day (0-287) of the last row", 0, 287,
                                   int(default_step),
                                   help="5-minute slot of the day. If slot 0 were midnight, slot "
                                        "96 would be 08:00, but the dataset's clock alignment is "
                                        "not documented."))
        probs = validate_window(window)
        if probs:
            for p in probs:
                st.error(p)
            st.stop()
        for note in out_of_training_range(window):
            st.warning(note)
        preds = forecast_from_window(cart, window, sensor, day, step)
        hz = cart.horizons
        rows = []
        for m, v in preds.items():
            r = {"model": MODEL_LABELS.get(m, m)}
            r.update({f"+{5 * h} min": float(v[j]) for j, h in enumerate(hz)})
            rows.append(r)
        if actual_future is not None:
            r = {"model": "ACTUAL (historical test data)"}
            r.update({f"+{5 * h} min": float(actual_future[j]) for j, h in enumerate(hz)})
            rows.append(r)
        table = pd.DataFrame(rows)
        st.subheader("Predicted speed (mph)")
        st.dataframe(table.style.format({c: "{:.1f}" for c in table.columns if c != "model"}),
                     use_container_width=True, hide_index=True)
        fig = go.Figure(go.Scatter(x=[-5 * (11 - i) for i in range(12)], y=window[:, 0],
                                   name="your input (speed)", line=dict(color=COLORS["actual"], width=2)))
        for m, v in preds.items():
            fig.add_trace(go.Scatter(x=[5 * h for h in hz], y=v, mode="lines+markers",
                                     name=MODEL_LABELS.get(m, m), line=dict(color=COLORS.get(m))))
        if actual_future is not None:
            fig.add_trace(go.Scatter(x=[5 * h for h in hz], y=actual_future, mode="markers",
                                     name="actual (test data)",
                                     marker=dict(color="#111", symbol="x", size=10)))
        fig.add_vline(x=0, line_dash="dash", line_color="#888", annotation_text="now")
        fig.update_layout(title="Speed: last hour (input) and forecasts",
                          xaxis_title="minutes relative to the last reading", yaxis_title="speed (mph)")
        st.plotly_chart(fig_style(fig, 420), use_container_width=True)
        best = "gru" if "gru" in preds else "hgb_nospatial"
        st.success(f"Best validated model ({MODEL_LABELS.get(best, best)}): "
                   f"{preds[best][-1]:.1f} mph expected 60 minutes after the last reading "
                   f"(now {window[-1, 0]:.1f} mph).")
        st.caption("Not used here: " + "; ".join(f"{MODEL_LABELS.get(k, k)} ({v})"
                                                  for k, v in SKIPPED_MODELS.items())
                   + ". Typical test error at 60 min is about 2.2 mph MAE, much larger during "
                     "sudden slow-downs (see Model Evaluation).")

    # ------------------------------------------------------------------ Video Speed
    elif page == "Video Speed":
        import hashlib

        from src.vision.vehicle_speed import detector_available

        st.header("Video Speed: estimate each vehicle's speed from a road video")
        if not detector_available():
            st.error("The video detector is not installed. Run `.\\setup.ps1` (without -NoVideo).")
            st.stop()
        from src.vision.synthetic import make_synthetic_video
        from src.vision.vehicle_speed import (TrapConfig, draw_lines, load_detector, track_video,
                                              video_info, write_annotated_video)

        with st.expander("How it works and what you need (read first)", expanded=False):
            st.markdown(
                "1. Upload a video from a **fixed camera** (no panning/zooming).\n"
                "2. Place **line A** and **line B** across the road and enter the **real distance "
                "between them along the road in metres** (e.g. count lane-marking dashes; on many "
                "motorways one dash + gap is about 12 m, but measure or check local standards).\n"
                "3. Each car, motorcycle, bus or truck is detected (YOLOv8n, pretrained on COCO), "
                "tracked, and timed between the lines: speed = distance / time.\n\n"
                "Limits: the distance you enter dominates accuracy (10 % distance error = 10 % "
                "speed error). Lines must lie on the road surface; vehicles hidden behind others or "
                "with switched IDs may be missed or flagged. Night, rain and very small/distant "
                "vehicles reduce detection. Tested on a synthetic video (36 / 54 km/h measured as "
                "36.1 / 54.3) and on 5 held-out REAL clips with speed-meter truth (VS13 dataset): "
                "1.2 km/h average error, but there the line distance was calibrated from known "
                "speeds, not typed in. See reports/EXTERNAL_TESTS.md.")

        vid_dir = ROOT / "outputs" / "video"
        (vid_dir / "uploads").mkdir(parents=True, exist_ok=True)
        c1, c2 = st.columns([3, 2])
        up = c1.file_uploader("Road video (mp4, mov, avi, mkv)", type=["mp4", "mov", "avi", "mkv"])
        use_demo = c2.button("Use synthetic demo video (known speeds 36 & 54 km/h)")
        if use_demo:
            demo = vid_dir / "synthetic_demo.mp4"
            if not demo.exists():
                make_synthetic_video(demo)
            st.session_state["video_path"] = str(demo)
            st.session_state["is_demo"] = True
        if up is not None:
            data = up.getvalue()
            h = hashlib.sha1(data).hexdigest()[:12]
            p = vid_dir / "uploads" / f"{h}{Path(up.name).suffix.lower()}"
            if not p.exists():
                p.write_bytes(data)
            if st.session_state.get("video_path") != str(p):
                st.session_state["video_path"] = str(p)
                st.session_state["is_demo"] = False
        path = st.session_state.get("video_path")
        if not path:
            st.info("Upload a video or click the demo button.")
            st.stop()
        try:
            info = video_info(path)
        except Exception as ex:
            st.error(f"Cannot read this video: {ex}")
            st.stop()
        demo_mode = st.session_state.get("is_demo", False)
        st.caption(f"{Path(path).name}: {info['width']}x{info['height']}, {info['fps']:.2f} fps, "
                   f"{(info['duration_s'] or 0):.1f} s" + (" (SYNTHETIC DEMO)" if demo_mode else ""))

        c1, c2, c3 = st.columns(3)
        orient = c1.radio("Traffic moves ...", ["up/down in the image (horizontal lines)",
                                                "left/right in the image (vertical lines)"])
        orientation = "horizontal" if orient.startswith("up") else "vertical"
        la = c2.slider("Line A position (% of frame)", 5, 95, 35) / 100
        lb = c3.slider("Line B position (% of frame)", 5, 95, 85) / 100
        c1, c2, c3, c4 = st.columns(4)
        dist = c1.number_input("Real distance between lines (m)", 1.0, 1000.0,
                               20.0 if demo_mode else 20.0, step=0.5)
        conf = c2.slider("Detection confidence", 0.10, 0.90, 0.30, 0.05)
        stride = c3.selectbox("Process every n-th frame", [1, 2, 3], index=0,
                              help="Higher = faster but coarser timing.")
        max_s = c4.number_input("Max seconds to analyse", 5.0, 300.0, 60.0, step=5.0)
        try:
            cfg = TrapConfig(la, lb, float(dist), orientation, float(conf), int(stride), float(max_s))
            cfg.validate()
        except ValueError as ex:
            st.error(str(ex))
            st.stop()
        st.image(draw_lines(info["first_frame_rgb"], cfg),
                 caption="First frame with your measurement lines; adjust until both lines sit on "
                         "the road at points whose distance you know.", use_container_width=True)

        @st.cache_resource(show_spinner="Loading vehicle detector ...")
        def _detector():
            return load_detector()

        run_key = (path, la, lb, dist, orientation, conf, stride, max_s)
        if st.button("Measure vehicle speeds", type="primary"):
            bar = st.progress(0.0, text="Detecting and tracking vehicles ...")
            res = track_video(path, cfg, _detector(), progress=lambda f: bar.progress(
                f, text=f"Detecting and tracking vehicles ... {f * 100:.0f}%"))
            bar.progress(1.0, text="Writing annotated video ...")
            out = vid_dir / f"annotated_{Path(path).stem}.mp4"
            write_annotated_video(path, res, cfg, out)
            bar.empty()
            st.session_state["video_result"] = (run_key, res.measurements, str(out),
                                                res.frames_processed)
        saved = st.session_state.get("video_result")
        if saved and saved[0] == run_key:
            _, dfm, out, nproc = saved
            ok = dfm[dfm.status == "measured"]
            c = st.columns(4)
            c[0].metric("Vehicles tracked", len(dfm))
            c[1].metric("Speeds measured", len(ok))
            c[2].metric("Median speed", f"{ok.speed_kmh.median():.1f} km/h" if len(ok) else "n/a")
            c[3].metric("Fastest", f"{ok.speed_kmh.max():.1f} km/h" if len(ok) else "n/a")
            if demo_mode:
                st.info("Synthetic demo ground truth: lane 1 bus (down, A->B) 36.0 km/h, "
                        "lane 2 bus (up, B->A) 54.0 km/h (with the default 35 % / 85 % lines and "
                        "20 m). Other line/distance settings change the expected values.")
            st.video(out)
            st.dataframe(dfm.style.format({"speed_kmh": "{:.1f}", "speed_mph": "{:.1f}",
                                           "travel_time_s": "{:.2f}", "t_line_A_s": "{:.2f}",
                                           "t_line_B_s": "{:.2f}", "mean_conf": "{:.2f}"},
                                          na_rep="-"),
                         use_container_width=True, hide_index=True)
            st.download_button("Download measurements (CSV)", dfm.to_csv(index=False),
                               "vehicle_speeds.csv", "text/csv")
            if len(dfm) and not len(ok):
                st.warning("Vehicles were tracked but none crossed both lines: move the lines "
                           "so vehicles pass through both.")
        elif saved:
            st.caption("Settings changed: click 'Measure vehicle speeds' to re-run.")


if __name__ == "__main__":
    main()
