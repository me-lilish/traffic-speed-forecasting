"""End-to-end pipeline: download -> inspect -> preprocess -> train/select (val) -> test once.

Usage (PowerShell, from the project folder):
    .\\.venv\\Scripts\\python.exe run_pipeline.py                 # full FINAL run
    .\\.venv\\Scripts\\python.exe run_pipeline.py --quick-dev     # small, labelled QUICK-DEV
    .\\.venv\\Scripts\\python.exe run_pipeline.py --no-gru        # skip the optional GRU
    .\\.venv\\Scripts\\python.exe run_pipeline.py --steps prepare,train

Quick-dev outputs go to *_quickdev folders and are stamped "QUICK-DEV (not final)".
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.loading import CHANNELS, SPEED, load_edges, load_series
from src.data.preprocessing import (ChannelScaler, chronological_split, clean_tensor,
                                    sensor_encoding, window_accounting, window_times)
from src.features.build_features import (FeatureBuilder, neighbour_weights, targets,
                                         window_index)
from src.models.baselines import MovingAverageBaseline, PersistenceBaseline
from src.models.evaluate import (condition_breakdown, metrics_table, per_sensor_mae)
from src.models.train import (GRUForecaster, HGBForecaster, RidgeForecaster, save_sklearn,
                              torch_available)
from src.utils.config import PROJECT_ROOT, load_config, resolve, run_label
from src.utils.reproducibility import set_seed

# joblib/loky cannot query physical cores on some Windows setups (noisy warning); fix it.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

ALL_STEPS = ("download", "inspect", "prepare", "train", "evaluate")


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


# ============================================================================ prepare
def validate_graph(x_clean, edges, n_sensors, seed=0) -> dict:
    """Empirical check of the sensor-id mapping: speeds of graph-connected sensors should be
    more correlated than speeds of random sensor pairs if edge ids index the series axis."""
    rng = np.random.default_rng(seed)
    sp = x_clean[..., SPEED].astype(np.float64)
    sp = (sp - sp.mean(0)) / (sp.std(0) + 1e-9)
    f = edges.from_id.to_numpy().astype(int)
    t = edges.to_id.to_numpy().astype(int)
    ok = (f < n_sensors) & (t < n_sensors) & (f != t)
    f, t = f[ok], t[ok]
    T = sp.shape[0]
    conn = np.array([float(sp[:, a] @ sp[:, b] / T) for a, b in zip(f, t)])
    ra = rng.integers(0, n_sensors, size=2000)
    rb = rng.integers(0, n_sensors, size=2000)
    keep = ra != rb
    rand = np.array([float(sp[:, a] @ sp[:, b] / T) for a, b in zip(ra[keep], rb[keep])])
    pairs = set(zip(f.tolist(), t.tolist()))
    sym = np.mean([(b, a) in pairs for a, b in pairs]) if pairs else 0.0
    res = {
        "n_edges_used": int(len(f)),
        "median_corr_connected": float(np.median(conn)) if len(conn) else None,
        "median_corr_random_pairs": float(np.median(rand)),
        "fraction_edges_with_reverse": float(sym),
        "distance_units": "metres (dataset card: cost = road distance in metres)",
        "direction_treatment": "undirected (symmetrised); neighbours on both sides used",
    }
    res["mapping_supported"] = bool(len(conn) > 0 and res["median_corr_connected"]
                                    > res["median_corr_random_pairs"] + 0.05)
    return res


def step_prepare(cfg, log) -> dict:
    proc = resolve(cfg, "processed")
    x = load_series(cfg)
    edges = load_edges(cfg)
    log(f"loaded series tensor {x.shape} channels={CHANNELS}, edges={len(edges)}")
    if cfg["quick_dev_mode"]:
        q = cfg["quick_dev"]
        x = x[: q["max_steps"], : q["max_sensors"]]
        edges = edges[(edges.from_id < q["max_sensors"]) & (edges.to_id < q["max_sensors"])]
        log(f"QUICK-DEV crop -> {x.shape}, edges={len(edges)}")
    T, N, _ = x.shape
    cl = cfg["cleaning"]
    x_clean, valid, crep = clean_tensor(x, cl["speed_min"], cl["speed_max"])
    del x
    log(f"cleaning: {crep}")
    b = chronological_split(T, cfg["split"]["train"], cfg["split"]["val"])
    L = cfg["problem"]["lookback"]
    H = cfg["problem"]["horizons"]
    acct = window_accounting(b, L, max(H))
    log(f"split boundaries: {b.as_dict()}")
    for k, v in acct.items():
        log(f"  {k}: {v}")
    scaler = ChannelScaler().fit(x_clean, b.train)
    enc = sensor_encoding(x_clean, b.train)
    gval = validate_graph(x_clean[b.train[0]:b.train[1]], edges, N, cfg["seed"])
    log(f"graph validation (train steps only): {gval}")
    spatial = bool(cfg["features"]["spatial"]["enabled"] and gval["mapping_supported"])
    W = neighbour_weights(edges, N) if spatial else None

    np.save(proc / "x_clean.npy", x_clean)
    np.save(proc / "valid_mask.npy", valid)
    joblib.dump({"scaler": scaler, "sensor_enc": enc, "W": W, "lookback": L, "horizons": H,
                 "channels": CHANNELS}, proc / "preprocess.joblib")
    meta = {
        "label": run_label(cfg), "T": T, "N": N, "channels": list(CHANNELS),
        "lookback": L, "horizons": H, "boundaries": b.as_dict(), "window_accounting": acct,
        "windows_per_split": {k: v["prediction_times"] * N for k, v in acct.items()},
        "cleaning": crep, "scaler": scaler.to_dict(), "spatial_enabled": spatial,
        "graph_validation": gval, "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (proc / "prep_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_prepared(cfg):
    proc = PROJECT_ROOT / cfg["paths"]["processed"]
    x_clean = np.load(proc / "x_clean.npy")
    valid = np.load(proc / "valid_mask.npy")
    pre = joblib.load(proc / "preprocess.joblib")
    meta = json.loads((proc / "prep_meta.json").read_text(encoding="utf-8"))
    return x_clean, valid, pre, meta


def split_windows(meta, N):
    L, H = meta["lookback"], meta["horizons"]
    out = {}
    for k in ("train", "val", "test"):
        times = window_times(tuple(meta["boundaries"][k]), L, max(H))
        out[k] = (times,) + window_index(times, N)
    return out


def build_matrix(fb, t, s, chunk=200_000):
    X = np.empty((len(t), fb.n_features), dtype=np.float32)
    for i in range(0, len(t), chunk):
        X[i:i + chunk] = fb.build(t[i:i + chunk], s[i:i + chunk])
    return X


# ============================================================================ train
def step_train(cfg, log, use_gru=True) -> dict:
    set_seed(cfg["seed"])
    mdir = resolve(cfg, "models")
    mets = resolve(cfg, "metrics")
    x_clean, valid, pre, meta = load_prepared(cfg)
    T, N = meta["T"], meta["N"]
    H = meta["horizons"]
    fb = FeatureBuilder(x_clean, pre["scaler"], pre["sensor_enc"], meta["lookback"], pre["W"])
    log(f"features ({fb.n_features}): {fb.names}")
    w = split_windows(meta, N)
    _, t_tr, s_tr = w["train"]
    _, t_v, s_v = w["val"]
    log(f"windows: train={len(t_tr):,} val={len(t_v):,} test={len(w['test'][1]):,}")

    t0 = time.time()
    Xv = build_matrix(fb, t_v, s_v)
    yv, mv = targets(x_clean, valid, t_v, s_v, H)
    last_v = fb.last_speed(t_v, s_v)
    log(f"val matrix {Xv.shape} built in {time.time() - t0:.0f}s")
    val_preds = {
        "persistence": PersistenceBaseline().predict(x_clean, t_v, s_v, H),
        "moving_average": MovingAverageBaseline(cfg["features"]["moving_average_window"])
        .predict(x_clean, t_v, s_v, H),
    }
    selection = {}

    # ---- Ridge: exact normal equations over ALL training windows --------------------
    t0 = time.time()
    rng = np.random.default_rng(cfg["seed"])
    ridge = RidgeForecaster(N, H, cfg["models"]["ridge"]["alpha_grid"])
    samp = rng.choice(len(t_tr), size=min(200_000, len(t_tr)), replace=False)
    ridge.set_scaling(fb.build(t_tr[samp], s_tr[samp]))
    n_used = 0
    for i in range(0, len(t_tr), 100_000):
        tb, sb = t_tr[i:i + 100_000], s_tr[i:i + 100_000]
        y, m = targets(x_clean, valid, tb, sb, H)
        keep = m.all(1)
        Xb = fb.build(tb[keep], sb[keep])
        ridge.partial_fit(Xb, sb[keep], y[keep] - fb.last_speed(tb[keep], sb[keep])[:, None])
        n_used += int(keep.sum())
    scores = ridge.select_alpha(Xv, s_v, last_v, yv, mv)
    ridge.strip()
    selection["ridge"] = {"train_rows_used": n_used, "val_MAE_by_alpha": scores,
                          "selected_alpha": dict(zip(map(str, H), ridge.alpha_)),
                          "seconds": round(time.time() - t0, 1)}
    log(f"ridge: {n_used:,} rows, alphas={ridge.alpha_} ({time.time() - t0:.0f}s)")
    val_preds["ridge"] = ridge.predict(Xv, s_v, last_v)
    save_sklearn(ridge, mdir / "ridge.joblib")

    # ---- HGB on a documented, seeded training sample --------------------------------
    hc = cfg["models"]["hgb"]
    n_s = min(hc["train_sample"], len(t_tr))
    hs = np.sort(np.random.default_rng(cfg["seed"] + 1).choice(len(t_tr), n_s, replace=False))
    Xh = build_matrix(fb, t_tr[hs], s_tr[hs])
    yh, mh = targets(x_clean, valid, t_tr[hs], s_tr[hs], H)
    last_h = fb.last_speed(t_tr[hs], s_tr[hs])
    np.save(mdir / "hgb_train_sample_index.npy", hs)
    variants = [("hgb", slice(None))]
    if fb.spatial:
        variants.append(("hgb_nospatial", slice(0, fb.n_features - 2)))
    for name, cols in variants:
        t0 = time.time()
        log(f"training {name} on {n_s:,} sampled train windows")
        hgb = HGBForecaster(H, hc["max_iter"], hc["learning_rate_grid"], hc["max_leaf_nodes"],
                            hc["early_stopping_rounds"], cfg["seed"])
        sel = hgb.fit_select(Xh[:, cols], last_h, yh, mh, Xv[:, cols], last_v, yv, mv, log)
        hgb.feature_cols = cols
        selection[name] = {"train_sample": n_s, "by_horizon_lr": sel,
                           "seconds": round(time.time() - t0, 1)}
        val_preds[name] = hgb.predict(Xv[:, cols], last_v)
        save_sklearn(hgb, mdir / f"{name}.joblib")
    del Xh

    # ---- optional GRU ----------------------------------------------------------------
    gc = cfg["models"]["gru"]
    if use_gru and gc["enabled"] and torch_available():
        t0 = time.time()
        log("training gru (torch CPU)")
        try:
            gru = GRUForecaster(N, H, float(pre["scaler"].std_[SPEED]), gc["hidden"],
                                gc["layers"], gc["embed_dim"], cfg["seed"])
            vs = np.random.default_rng(cfg["seed"] + 2).choice(len(t_v), min(200_000, len(t_v)),
                                                               replace=False)
            hist = gru.fit(fb, x_clean, valid, t_tr, s_tr, t_v[vs], s_v[vs], yv[vs], mv[vs],
                           epochs=gc["epochs"], batch_size=gc["batch_size"], lr=gc["lr"],
                           patience=gc["patience"],
                           samples_per_epoch=gc.get("samples_per_epoch", 600_000),
                           max_threads=gc["max_threads"], log=log)
            gru.save(mdir / "gru.pt")
            val_preds["gru"] = gru.predict(fb, t_v, s_v)
            selection["gru"] = {"history": hist, "best_epoch": gru.best_epoch_,
                                "early_stop_subset_val_windows": int(len(vs)),
                                "seconds": round(time.time() - t0, 1)}
        except Exception as ex:  # record, never silently skip
            log(f"GRU FAILED: {ex!r} -- continuing without it")
            selection["gru"] = {"status": "failed", "error": repr(ex)}
    else:
        reason = ("disabled by flag/config" if not (use_gru and gc["enabled"])
                  else "torch not importable")
        log(f"GRU skipped: {reason}")
        selection["gru"] = {"status": "skipped", "reason": reason}

    val_df = metrics_table(yv, mv, val_preds, H, cfg["cleaning"]["mape_min_actual"], "val")
    val_df["label"] = run_label(cfg)
    val_df.to_csv(mets / "val_metrics.csv", index=False)
    best = {}
    for h in H:
        g = val_df[val_df.horizon == h].sort_values("MAE")
        best[str(h)] = g.iloc[0].model
    selection["selected_by_val_MAE"] = best
    log(f"validation-selected model per horizon: {best}")
    (mets / "model_selection.json").write_text(json.dumps(selection, indent=2, default=str),
                                               encoding="utf-8")
    return selection


# ============================================================================ evaluate
def load_models(cfg, n_sensors):
    from src.models.train import load_sklearn

    mdir = PROJECT_ROOT / cfg["paths"]["models"]
    out = {}
    for name in ("ridge", "hgb", "hgb_nospatial"):
        p = mdir / f"{name}.joblib"
        if p.exists():
            out[name] = load_sklearn(p)
    if (mdir / "gru.pt").exists() and torch_available():
        out["gru"] = GRUForecaster.load(mdir / "gru.pt")
    return out


def predict_all(models, fb, x_clean, t, s, H, ma_window, X=None):
    X = build_matrix(fb, t, s) if X is None else X
    last = fb.last_speed(t, s)
    preds = {
        "persistence": PersistenceBaseline().predict(x_clean, t, s, H),
        "moving_average": MovingAverageBaseline(ma_window).predict(x_clean, t, s, H),
    }
    for name, m in models.items():
        if name == "ridge":
            preds[name] = m.predict(X, s, last)
        elif name.startswith("hgb"):
            preds[name] = m.predict(X[:, m.feature_cols], last)
        elif name == "gru":
            preds[name] = m.predict(fb, t, s)
    return preds


def step_evaluate(cfg, log) -> pd.DataFrame:
    from src.visualization import plots

    label = run_label(cfg)
    mets = resolve(cfg, "metrics")
    figs = resolve(cfg, "figures")
    preds_dir = resolve(cfg, "predictions")
    x_clean, valid, pre, meta = load_prepared(cfg)
    N, H = meta["N"], meta["horizons"]
    fb = FeatureBuilder(x_clean, pre["scaler"], pre["sensor_enc"], meta["lookback"], pre["W"])
    times, t_te, s_te = split_windows(meta, N)["test"]
    models = load_models(cfg, N)
    log(f"TEST evaluation (run once) of: persistence, moving_average, {list(models)}")
    preds = predict_all(models, fb, x_clean, t_te, s_te, H,
                        cfg["features"]["moving_average_window"])
    y, m = targets(x_clean, valid, t_te, s_te, H)
    df = metrics_table(y, m, preds, H, cfg["cleaning"]["mape_min_actual"], "test")
    df["label"] = label
    sel = json.loads((mets / "model_selection.json").read_text(encoding="utf-8"))
    df["val_selected"] = [sel["selected_by_val_MAE"].get(str(r.horizon)) == r.model
                          for r in df.itertuples()]
    df.to_csv(mets / "test_metrics.csv", index=False)
    log("\n" + df[["model", "minutes", "MAE", "RMSE", "R2", "MAPE", "WAPE",
                   "MAE_vs_persistence_pct", "val_selected"]].round(4).to_string(index=False))

    # breakdowns
    last = fb.last_speed(t_te, s_te)
    cond = condition_breakdown(y, m, preds, last, H, cfg["cleaning"]["congestion_speed"])
    cond.to_csv(mets / "test_condition_breakdown.csv", index=False)
    smae = {k: per_sensor_mae(y, m, p, s_te, N) for k, p in preds.items()}
    rows = []
    for k, arr in smae.items():
        for j, h in enumerate(H):
            for s in range(N):
                rows.append({"model": k, "horizon": h, "sensor": s, "MAE": arr[s, j]})
    pd.DataFrame(rows).to_csv(mets / "test_per_sensor_mae.csv", index=False)

    # predictions saved as compact (n_times, N, H) arrays for the dashboard
    nT = len(times)
    np.savez_compressed(
        preds_dir / "test_predictions.npz", times=times, horizons=np.array(H),
        y=y.reshape(nT, N, len(H)), mask=m.reshape(nT, N, len(H)),
        **{f"pred_{k}": v.reshape(nT, N, len(H)) for k, v in preds.items()},
    )
    (preds_dir / "README.txt").write_text(
        f"{label} historical-benchmark predictions on the TEST split (not live forecasts).\n"
        "test_predictions.npz: times (prediction time index t), horizons, y (actual future "
        "speed), mask (valid target), pred_<model> arrays shaped (n_times, n_sensors, n_h).\n",
        encoding="utf-8")

    # figures (masked points only)
    allm = m.all(1)
    yy = y[allm]
    pp = {k: v[allm] for k, v in preds.items()}
    plots.horizon_comparison(df, figs / "test_horizon_comparison.png", label)
    show = [k for k in ("persistence", "ridge", "hgb", "gru") if k in pp]
    plots.actual_vs_predicted(yy, {k: pp[k] for k in show}, H, figs / "test_actual_vs_pred.png",
                              label, seed=cfg["seed"])
    plots.residuals(yy, {k: pp[k] for k in show}, H, figs / "test_residuals.png", label)
    plots.abs_error_distribution(yy, {k: pp[k] for k in show}, H,
                                 figs / "test_error_distribution.png", label)
    plots.per_sensor_summary({k: smae[k] for k in show}, H, figs / "test_per_sensor.png", label)
    rng = np.random.default_rng(cfg["seed"])
    s_ex = int(rng.integers(N))
    ti = np.where((times > times[0] + 36))[0]
    sp = x_clean[..., SPEED]
    drops = sp[times[ti], s_ex] - sp[np.minimum(times[ti] + 12, sp.shape[0] - 1), s_ex]
    for tag, k in (("typical", int(ti[len(ti) // 2])), ("largest_drop", int(ti[np.argmax(drops)]))):
        t_ex = int(times[k])
        r = k * N + s_ex
        plots.example_forecast(sp, t_ex, s_ex, None, {n: preds[n][r] for n in show}, H,
                               meta["lookback"], figs / f"test_example_{tag}.png", label)
    return df


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick-dev", action="store_true")
    ap.add_argument("--no-gru", action="store_true")
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--clean", action="store_true",
                    help="delete this mode's processed data/models/metrics/predictions first")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, quick_dev=a.quick_dev)
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in ALL_STEPS]
    if bad:
        ap.error(f"unknown steps {bad}")
    if a.clean:
        # metrics/ is not wiped (dataset_summary.json lives there); its run files are overwritten
        for k in ("processed", "models", "predictions"):
            p = PROJECT_ROOT / cfg["paths"][k]
            if p.exists() and p.is_relative_to(PROJECT_ROOT):
                shutil.rmtree(p)
    log = Logger(resolve(cfg, "metrics") / "pipeline_log.txt")
    log(f"===== pipeline start: mode={run_label(cfg)} steps={steps} =====")
    t_all = time.time()
    status = {}
    for st in steps:
        t0 = time.time()
        try:
            if st == "download":
                from src.data.download import download

                man = download(cfg)
                log(f"download: {json.dumps(man['downloaded'])}")
            elif st == "inspect":
                from src.data.inspection import inspect

                s = inspect(cfg)
                log(f"inspect: shape={s['shape']} dims_match_docs={s['dims_match_docs']}")
            elif st == "prepare":
                step_prepare(cfg, log)
            elif st == "train":
                step_train(cfg, log, use_gru=not a.no_gru)
            elif st == "evaluate":
                step_evaluate(cfg, log)
            status[st] = {"ok": True, "seconds": round(time.time() - t0, 1)}
        except Exception as ex:
            status[st] = {"ok": False, "error": repr(ex)}
            log(f"STEP {st} FAILED: {ex!r}")
            raise
    status["total_seconds"] = round(time.time() - t_all, 1)
    status["mode"] = run_label(cfg)
    (resolve(cfg, "metrics") / "run_status.json").write_text(json.dumps(status, indent=2),
                                                             encoding="utf-8")
    log(f"===== pipeline done in {status['total_seconds']}s =====")
    return status


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
