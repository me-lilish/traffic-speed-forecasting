"""Reproducible inspection of the raw PEMS04 files.

Produces outputs/metrics/dataset_summary.json (machine-readable, used by the docs and the
dashboard) and figures in outputs/figures/. Everything is computed from the raw files; no
values are typed in by hand.

Run:  .venv\\Scripts\\python.exe -m src.data.inspection
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data.loading import CHANNELS, SPEED, raw_paths, series_to_tensor
from src.utils.config import PROJECT_ROOT, load_config, resolve


def _schema(path: Path) -> dict:
    pf = pq.ParquetFile(path)
    return {
        "columns": {f.name: str(f.type) for f in pf.schema_arrow},
        "num_rows": pf.metadata.num_rows,
        "num_row_groups": pf.metadata.num_row_groups,
        "file_metadata_keys": [k.decode() for k in (pf.schema_arrow.metadata or {}).keys()],
        "bytes": path.stat().st_size,
    }


def _stats(v: np.ndarray) -> dict:
    v = v.ravel().astype(np.float64)
    fin = np.isfinite(v)
    vf = v[fin]
    q = np.percentile(vf, [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100])
    q1, q3 = q[4], q[6]
    iqr = q3 - q1
    return {
        "n": int(v.size), "nan": int((~fin).sum()), "zeros": int((vf == 0).sum()),
        "negative": int((vf < 0).sum()), "mean": float(vf.mean()), "std": float(vf.std()),
        "percentiles": dict(zip(["min", "p0.1", "p1", "p5", "p25", "p50", "p75", "p95", "p99",
                                 "p99.9", "max"], [float(a) for a in q])),
        "iqr_outliers_3x": int(((vf < q1 - 3 * iqr) | (vf > q3 + 3 * iqr)).sum()),
        "n_unique": int(len(np.unique(vf))),
        "frac_non_integer": float(np.mean(np.abs(vf - np.round(vf)) > 1e-9)),
    }


def _longest_constant_runs(x2d: np.ndarray, min_len: int = 12) -> dict:
    """Runs of identical consecutive values per sensor (a sign of imputation / stuck sensors)."""
    same = np.diff(x2d, axis=0) == 0
    total_steps_in_runs = 0
    max_run = 0
    sensors_with_runs = 0
    for s in range(x2d.shape[1]):
        col = same[:, s].astype(np.int8)
        if not col.any():
            continue
        d = np.diff(np.concatenate([[0], col, [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        lens = ends - starts + 1  # +1: run of k equal diffs = k+1 equal values
        long = lens[lens >= min_len]
        if len(long):
            sensors_with_runs += 1
            total_steps_in_runs += int(long.sum())
            max_run = max(max_run, int(long.max()))
    return {"min_run_len": min_len, "sensors_with_runs": sensors_with_runs,
            "values_in_runs": total_steps_in_runs, "longest_run_steps": max_run}


def inspect(cfg: dict | None = None, make_figures: bool = True) -> dict:
    from src.visualization import plots

    cfg = cfg or load_config()
    paths = raw_paths(cfg)
    fig_dir = PROJECT_ROOT / "outputs" / "figures"  # dataset figures are mode-independent
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"files": {}, "label": "computed from raw files by src/data/inspection.py"}
    manifest_p = PROJECT_ROOT / cfg["paths"]["raw"] / "download_manifest.json"
    if manifest_p.exists():
        summary["download_manifest"] = json.loads(manifest_p.read_text(encoding="utf-8"))
    for k, p in paths.items():
        summary["files"][k] = _schema(p) if p.exists() else {"exists": False}

    # --- series -------------------------------------------------------------------
    df = pd.read_parquet(paths["series"])
    summary["series_columns"] = list(df.columns)
    list_cols = [c for c in df.columns if isinstance(df[c].iloc[0], (list, np.ndarray))]
    summary["vector_lengths"] = {c: sorted({len(v) for v in df[c]}) for c in list_cols}
    other_cols = [c for c in df.columns if c not in list_cols]
    summary["non_vector_columns"] = {c: {"dtype": str(df[c].dtype),
                                         "first": str(df[c].iloc[0]), "last": str(df[c].iloc[-1])}
                                     for c in other_cols}
    x = series_to_tensor(df)  # (T, N, C) in CHANNELS order, by NAME
    T, N, C = x.shape
    summary["shape"] = {"T": T, "N": N, "C": C, "channels_order_in_project": list(CHANNELS)}
    summary["expected"] = {"T": cfg["dataset"]["expected_steps"],
                           "N": cfg["dataset"]["expected_sensors"]}
    summary["dims_match_docs"] = bool(T == cfg["dataset"]["expected_steps"]
                                      and N == cfg["dataset"]["expected_sensors"])
    summary["first_record"] = {c: [round(float(v), 4) for v in x[0, :5, i]]
                               for i, c in enumerate(CHANNELS)}
    summary["last_record"] = {c: [round(float(v), 4) for v in x[-1, :5, i]]
                              for i, c in enumerate(CHANNELS)}
    summary["channel_stats"] = {c: _stats(x[..., i]) for i, c in enumerate(CHANNELS)}
    summary["constant_runs_12plus"] = {c: _longest_constant_runs(x[..., i])
                                       for i, c in enumerate(CHANNELS)}

    # zero-speed analysis: are zero speeds accompanied by zero flow (sensor outage) or not?
    sp, fl, oc = x[..., 0], x[..., 1], x[..., 2]
    zs = sp == 0
    summary["zero_speed"] = {
        "count": int(zs.sum()),
        "with_zero_flow": int((zs & (fl == 0)).sum()),
        "with_zero_occupancy": int((zs & (oc == 0)).sum()),
    }
    zf = fl == 0
    summary["zero_flow"] = {
        "count": int(zf.sum()),
        "with_zero_occupancy": int((zf & (oc == 0)).sum()),
        "speed_when_flow_zero": _stats(sp[zf]) if zf.any() else None,
        "sensors_affected": int(zf.any(0).sum()),
        "steps_with_all_sensors_zero_flow": int(zf.all(1).sum()),
        "interpretation": ("Speed is never 0 and never missing, even when flow and occupancy "
                           "are 0, so speed at those points cannot be a measurement of passing "
                           "vehicles; it is most likely PeMS-imputed/default speed."),
    }
    # simultaneous constancy of all channels (stuck / imputed rows)
    same_all = ((np.diff(sp, axis=0) == 0) & (np.diff(fl, axis=0) == 0)
                & (np.diff(oc, axis=0) == 0))
    summary["all_channels_unchanged_vs_previous_step"] = {
        "count": int(same_all.sum()), "fraction": float(same_all.mean())}
    summary["speed_decimals"] = {
        "frac_values_on_0.1_grid": float(np.mean(np.abs(sp * 10 - np.round(sp * 10)) < 1e-3))}
    allzero = (sp == 0) & (fl == 0) & (oc == 0)
    summary["all_channels_zero"] = {"count": int(allzero.sum()),
                                    "steps_with_any": int(allzero.any(1).sum())}
    summary["sensors_constant_speed"] = int((sp.std(0) == 0).sum())

    # channel-meaning plausibility checks (values, not positions)
    summary["channel_plausibility"] = {
        "speed_median_in_mph_freeway_range_40_75": bool(40 <= np.median(sp) <= 75),
        "occupancy_within_0_1": bool(np.nanmin(oc) >= 0 and np.nanmax(oc) <= 1),
        "flow_mostly_integer_counts": bool(summary["channel_stats"]["flow"]["frac_non_integer"] < 0.05),
        "corr_speed_occupancy": float(np.corrcoef(sp.ravel()[::7], oc.ravel()[::7])[0, 1]),
        "corr_flow_occupancy": float(np.corrcoef(fl.ravel()[::7], oc.ravel()[::7])[0, 1]),
    }

    # temporal order / interval: no timestamp column -> order = row order; verify periodicity
    ac = None
    if make_figures:
        ac = plots.autocorrelation(x, SPEED, fig_dir / "speed_autocorrelation.png")
    else:
        msp = sp.mean(1) - sp.mean()
        f = np.fft.rfft(msp, n=2 * T)
        ac = np.fft.irfft(f * np.conj(f))[:2101]
        ac /= ac[0]
    local = {k: float(ac[k]) for k in (144, 288, 432, 1008, 2016) if k < len(ac)}
    peak_day = int(np.argmax(ac[200:400]) + 200)
    peak_week = int(np.argmax(ac[1800:2100]) + 1800)
    step_col = None
    for c in df.columns:
        if c in list_cols:
            continue
        v = df[c].to_numpy()
        if np.issubdtype(v.dtype, np.integer):
            step_col = {"column": c, "dtype": str(v.dtype), "first": int(v[0]), "last": int(v[-1]),
                        "is_0_to_T_minus_1_consecutive": bool(np.array_equal(v, np.arange(T))),
                        "meaning": "integer step index (NOT a date/clock timestamp)"}
    summary["temporal"] = {
        "step_index_column": step_col,
        "datetime_column_present": bool(any(np.issubdtype(df[c].dtype, np.datetime64)
                                            for c in other_cols)),
        "autocorr_at_lags": local,
        "autocorr_peak_in_200_400": peak_day,
        "autocorr_peak_in_1800_2100": peak_week,
        "interpretation": ("A dominant peak at lag 288 (= 24 h at 5 min) supports the "
                           "documented 5-min interval and contiguous, ordered rows. Absolute "
                           "dates/clock times are NOT in the files and are not used."),
        "days_equivalent": T / 288,
    }

    # --- edges --------------------------------------------------------------------
    edges = pd.read_parquet(paths["edges"])
    e = {"columns": {c: str(t) for c, t in edges.dtypes.items()}, "n_edges": int(len(edges))}
    if {"from_id", "to_id"}.issubset(edges.columns):
        f_, t_ = edges.from_id.to_numpy(), edges.to_id.to_numpy()
        pairs = set(zip(f_.tolist(), t_.tolist()))
        rev = sum((b, a) in pairs for a, b in pairs)
        nodes = np.union1d(f_, t_)
        e.update({
            "id_min": int(nodes.min()), "id_max": int(nodes.max()),
            "n_nodes_in_edges": int(len(nodes)),
            "ids_within_sensor_axis": bool(nodes.min() >= 0 and nodes.max() < N),
            "self_loops": int((f_ == t_).sum()),
            "duplicate_pairs": int(len(edges) - len(pairs)),
            "pairs_with_reverse_edge_present": int(rev),
            "isolated_sensors": int(N - len(nodes)),
            "first_rows": edges.head(5).to_dict("records"),
        })
    if "cost" in edges.columns:
        e["cost_stats"] = _stats(edges.cost.to_numpy())
    try:
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(N))
        G.add_edges_from(zip(edges.from_id, edges.to_id))
        comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
        e["connected_components"] = len(comps)
        e["largest_component"] = comps[0]
        degs = np.array([d for _, d in G.degree()])
        e["degree"] = {"mean": float(degs.mean()), "max": int(degs.max()),
                       "zero": int((degs == 0).sum())}
    except Exception as ex:  # pragma: no cover
        e["graph_error"] = str(ex)
    summary["edges"] = e

    # --- sensors ------------------------------------------------------------------
    sp_path = paths.get("sensors")
    if sp_path is not None and sp_path.exists():
        sens = pd.read_parquet(sp_path)
        summary["sensors"] = {"columns": {c: str(t) for c, t in sens.dtypes.items()},
                              "n_rows": int(len(sens)),
                              "first_rows": sens.head(5).astype(str).to_dict("records")}
    else:
        summary["sensors"] = {"exists": False}

    # --- figures ------------------------------------------------------------------
    if make_figures:
        plots.channel_distributions(x, CHANNELS, fig_dir / "channel_distributions.png")
        rng = np.random.default_rng(cfg["seed"])
        ids = sorted(rng.choice(N, size=4, replace=False).tolist())
        from src.data.preprocessing import chronological_split

        b = chronological_split(T, cfg["split"]["train"], cfg["split"]["val"])
        plots.speed_over_time(x, ids, fig_dir / "speed_over_time.png",
                              boundaries=[(b.val[0], "val start"), (b.test[0], "test start")])
        plots.speed_over_time(x, ids, fig_dir / "speed_first_week.png", n_steps=2016)
        plots.sensor_comparison(x, fig_dir / "sensor_comparison.png")
        plots.channel_correlation(x, CHANNELS, fig_dir / "channel_correlation.png")
        plots.phase_profiles(x, SPEED, fig_dir / "daily_phase_profile.png")
        if summary["edges"].get("ids_within_sensor_axis"):
            plots.network_graph(edges, N, fig_dir / "network_graph.png", seed=cfg["seed"])
        summary["figures"] = sorted(p.name for p in fig_dir.glob("*.png"))

    out = metrics_dir / "dataset_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = inspect()
    print(json.dumps({k: s[k] for k in ("shape", "dims_match_docs", "channel_plausibility",
                                        "temporal")}, indent=2))
