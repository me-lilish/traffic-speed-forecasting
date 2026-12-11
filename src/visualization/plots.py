"""Static matplotlib figures for reports (the dashboard uses Plotly separately)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = {"persistence": "#7f7f7f", "moving_average": "#bcbd22", "ridge": "#1f77b4",
           "hgb": "#d62728", "gru": "#2ca02c", "hgb_nospatial": "#ff9896"}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path: Path, label: str | None = None):
    if label and label != "FINAL":
        fig.text(0.99, 0.01, label, ha="right", va="bottom", fontsize=8, color="crimson")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ dataset figures
def channel_distributions(x, channels, path):
    fig, axes = plt.subplots(1, len(channels), figsize=(14, 3.6))
    for i, c in enumerate(channels):
        v = x[..., i].ravel()
        axes[i].hist(v[np.isfinite(v)], bins=120, color="#4c72b0")
        axes[i].set_title(f"{c} (all sensors, all steps)")
        axes[i].set_yscale("log")
    _save(fig, path)


def speed_over_time(x, sensor_ids, path, speed_idx=0, n_steps=None, boundaries=None):
    T = x.shape[0] if n_steps is None else n_steps
    fig, ax = plt.subplots(figsize=(14, 4))
    for s in sensor_ids:
        ax.plot(np.arange(T), x[:T, s, speed_idx], lw=0.6, label=f"sensor {s}")
    ax.plot(np.arange(T), x[:T, :, speed_idx].mean(1), color="k", lw=0.8, label="network mean")
    if boundaries:
        for b, lab in boundaries:
            ax.axvline(b, color="crimson", ls="--", lw=1)
            ax.text(b, ax.get_ylim()[1], lab, color="crimson", fontsize=8, va="top")
    ax.set_xlabel("time step index (5 min each; calendar dates not documented)")
    ax.set_ylabel("speed")
    ax.legend(fontsize=7, ncol=6)
    _save(fig, path)


def sensor_comparison(x, path, speed_idx=0):
    sp = x[..., speed_idx]
    order = np.argsort(sp.mean(0))
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.boxplot(sp[:, order[:: max(1, len(order) // 40)]], showfliers=False)
    ax.set_title("Speed distribution for every ~8th sensor, sorted by mean speed")
    ax.set_xlabel("sensor (subset, sorted)")
    ax.set_ylabel("speed")
    ax.set_xticks([])
    _save(fig, path)


def channel_correlation(x, channels, path, sample=200_000, seed=0):
    rng = np.random.default_rng(seed)
    flat = x.reshape(-1, x.shape[-1])
    idx = rng.choice(len(flat), size=min(sample, len(flat)), replace=False)
    df = pd.DataFrame(flat[idx], columns=channels)
    corr = df.corr()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    im = axes[0].imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[0].set_xticks(range(len(channels)), channels)
    axes[0].set_yticks(range(len(channels)), channels)
    for i in range(len(channels)):
        for j in range(len(channels)):
            axes[0].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=axes[0])
    axes[0].set_title("Pearson correlation")
    sub = df.sample(20000, random_state=seed)
    axes[1].scatter(sub["occupancy"], sub["speed"], s=1, alpha=0.2)
    axes[1].set_xlabel("occupancy")
    axes[1].set_ylabel("speed")
    axes[2].scatter(sub["occupancy"], sub["flow"], s=1, alpha=0.2)
    axes[2].set_xlabel("occupancy")
    axes[2].set_ylabel("flow")
    axes[1].set_title("speed vs occupancy")
    axes[2].set_title("flow vs occupancy (fundamental diagram)")
    _save(fig, path)


def phase_profiles(x, speed_idx, path, steps_per_day=288):
    """Mean network speed by daily phase index and by day index (no clock/calendar labels)."""
    T = x.shape[0]
    sp = x[..., speed_idx].mean(1)
    phase = np.arange(T) % steps_per_day
    prof = pd.Series(sp).groupby(phase).mean()
    day = np.arange(T) // steps_per_day
    daily = pd.Series(sp).groupby(day).mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    axes[0].plot(prof.index, prof.values)
    axes[0].set_xlabel("step within 288-step period (phase; clock time NOT documented)")
    axes[0].set_ylabel("mean network speed")
    axes[0].set_title("Daily-period profile")
    axes[1].bar(daily.index, daily.values, color="#4c72b0")
    axes[1].set_ylim(daily.min() - 1, daily.max() + 1)
    axes[1].set_xlabel("288-step block index ('day' k, weekday unknown)")
    axes[1].set_title("Mean speed per 288-step block")
    _save(fig, path)


def autocorrelation(x, speed_idx, path, max_lag=2100):
    sp = x[..., speed_idx].mean(1).astype(np.float64)
    sp = sp - sp.mean()
    n = len(sp)
    f = np.fft.rfft(sp, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:max_lag + 1]
    ac /= ac[0]
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.plot(ac)
    for k in (288, 2016):
        ax.axvline(k, color="crimson", ls="--", lw=1)
        ax.text(k, 0.95, f"lag {k}", color="crimson", fontsize=8)
    ax.set_xlabel("lag (steps)")
    ax.set_title("Autocorrelation of network-mean speed")
    _save(fig, path)
    return ac


def network_graph(edges, n_sensors, path, seed=0):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(n_sensors))
    G.add_weighted_edges_from(zip(edges.from_id, edges.to_id, edges.cost))
    pos = nx.spring_layout(G, seed=seed, k=0.08, iterations=200)
    fig, ax = plt.subplots(figsize=(9, 9))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4, width=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=12, node_color="#1f77b4")
    ax.set_title("Sensor graph (force-directed layout; positions are NOT geographic)")
    ax.axis("off")
    _save(fig, path)


# ------------------------------------------------------------------ result figures
def horizon_comparison(df: pd.DataFrame, path, label=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, met in zip(axes, ("MAE", "RMSE", "R2")):
        for m, g in df.groupby("model"):
            g = g.sort_values("minutes")
            ax.plot(g.minutes, g[met], marker="o", label=m, color=PALETTE.get(m))
        ax.set_xlabel("horizon (minutes)")
        ax.set_title(f"Test {met}")
    axes[0].legend()
    _save(fig, path, label)


def actual_vs_predicted(y, preds: dict, horizons, path, label=None, sample=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(sample, len(y)), replace=False)
    models = list(preds)
    fig, axes = plt.subplots(len(models), len(horizons),
                             figsize=(3.4 * len(horizons), 3.2 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, h in enumerate(horizons):
            ax = axes[i, j]
            ax.scatter(y[idx, j], preds[m][idx, j], s=1, alpha=0.2, color=PALETTE.get(m))
            lim = [0, max(80, float(np.nanmax(y[idx, j])))]
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.set_title(f"{m}, {5 * h} min", fontsize=9)
            if j == 0:
                ax.set_ylabel("predicted")
            if i == len(models) - 1:
                ax.set_xlabel("actual")
    _save(fig, path, label)


def residuals(y, preds: dict, horizons, path, label=None):
    fig, axes = plt.subplots(1, len(horizons), figsize=(4 * len(horizons), 3.5))
    for j, h in enumerate(horizons):
        for m, p in preds.items():
            r = p[:, j] - y[:, j]
            axes[j].hist(np.clip(r, -30, 30), bins=120, histtype="step", label=m,
                         color=PALETTE.get(m), density=True)
        axes[j].set_yscale("log")
        axes[j].set_title(f"Residual (pred - actual), {5 * h} min")
    axes[0].legend(fontsize=7)
    _save(fig, path, label)


def abs_error_distribution(y, preds: dict, horizons, path, label=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    data, labels = [], []
    for j, h in enumerate(horizons):
        for m, p in preds.items():
            data.append(np.abs(p[:, j] - y[:, j]))
            labels.append(f"{m}\n{5 * h}m")
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=6, rotation=90)
    ax.set_ylabel("|error|")
    ax.set_title("Absolute error distribution (whiskers 1.5 IQR, outliers hidden)")
    _save(fig, path, label)


def per_sensor_summary(sensor_mae: dict, horizons, path, label=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    j = len(horizons) - 1
    for m, arr in sensor_mae.items():
        axes[0].plot(np.sort(arr[:, j]), label=m, color=PALETTE.get(m))
    axes[0].set_title(f"Per-sensor test MAE, sorted ({5 * horizons[j]} min)")
    axes[0].set_xlabel("sensor rank")
    axes[0].legend()
    if "persistence" in sensor_mae:
        for m, arr in sensor_mae.items():
            if m == "persistence":
                continue
            gain = sensor_mae["persistence"][:, j] - arr[:, j]
            axes[1].hist(gain, bins=60, histtype="step", label=m, color=PALETTE.get(m))
        axes[1].axvline(0, color="k", lw=0.8)
        axes[1].set_title("Per-sensor MAE improvement over persistence (>0 = better)")
        axes[1].legend()
    _save(fig, path, label)


def example_forecast(x_speed, t, s, y_future, preds_at, horizons, lookback, path, label=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    hist = np.arange(t - 3 * lookback + 1, t + 1)
    ax.plot(hist, x_speed[hist, s], color="k", label="observed history")
    fut = np.arange(t + 1, t + max(horizons) + 1)
    ax.plot(fut, x_speed[fut, s], color="k", ls=":", label="actual future")
    for m, p in preds_at.items():
        ax.plot([t + h for h in horizons], p, marker="o", label=m, color=PALETTE.get(m))
    ax.axvline(t, color="grey", ls="--")
    ax.set_title(f"Sensor {s}, prediction time t={t} (historical test example)")
    ax.set_xlabel("time step")
    ax.legend(fontsize=8)
    _save(fig, path, label)
