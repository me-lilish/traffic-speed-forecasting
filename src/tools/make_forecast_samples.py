"""Create ready-to-upload CSVs for the dashboard's "Your Own Data" page.

Each sample is a REAL 1-hour window from the held-out TEST period, chosen by a fixed rule
(not hand-picked): within each scenario, the window whose 60-min speed change is closest to
the scenario's median change. The README records the sensor, cycle position, the actual
future speeds and what the saved models predict, so the page's output can be checked.

Run:  .venv\\Scripts\\python.exe -m src.tools.make_forecast_samples
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.models.custom_input import forecast_from_window, load_custom_artifacts
from src.utils.config import PROJECT_ROOT, load_config

OUT = PROJECT_ROOT / "samples" / "your_own_data"
SCENARIOS = {
    "free_flow": ("speed >= 60 at t and |change in 60 min| < 2 mph",
                  lambda s0, d: (s0 >= 60) & (np.abs(d) < 2)),
    "slowdown": ("speed >= 55 at t, drops 10-25 mph within 60 min",
                 lambda s0, d: (s0 >= 55) & (d <= -10) & (d >= -25)),
    "breakdown": ("speed >= 55 at t, drops more than 25 mph within 60 min",
                  lambda s0, d: (s0 >= 55) & (d < -25)),
    "recovery": ("speed < 40 at t, recovers by more than 15 mph within 60 min",
                 lambda s0, d: (s0 < 40) & (d > 15)),
    "lasting_jam": ("speed < 40 at t and |change in 60 min| < 5 mph",
                    lambda s0, d: (s0 < 40) & (np.abs(d) < 5)),
}


def main():
    cfg = load_config()
    z = np.load(PROJECT_ROOT / cfg["paths"]["predictions"] / "test_predictions.npz")
    x = np.load(PROJECT_ROOT / cfg["paths"]["processed"] / "x_clean.npy", mmap_mode="r")
    art = load_custom_artifacts(cfg)
    times, y, mask = z["times"], z["y"], z["mask"]
    H = [int(h) for h in z["horizons"]]
    j60 = H.index(12)
    s0 = np.asarray(x[times, :, 0])                 # (n_times, N) speed at t
    d = y[:, :, j60] - s0                           # 60-min change
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (rule, fn) in SCENARIOS.items():
        sel = fn(s0, d) & mask[:, :, j60]
        ti, si = np.nonzero(sel)
        if len(ti) == 0:
            print(f"{name}: no window matches")
            continue
        med = np.median(d[ti, si])
        k = int(np.argmin(np.abs(d[ti, si] - med)))
        i, s = int(ti[k]), int(si[k])
        t = int(times[i])
        window = np.asarray(x[t - 11:t + 1, s, :], dtype=float)
        pd.DataFrame(window, columns=["speed", "flow", "occupancy"]).round(4).to_csv(
            OUT / f"{name}.csv", index=False)
        day, step = (t // 288) % 7, t % 288
        preds = forecast_from_window(art, window, s, day, step)
        rows.append({
            "file": f"{name}.csv", "rule": rule, "matching_windows": int(len(ti)),
            "sensor": s, "day_in_cycle": day, "step_in_day": step, "t": t,
            "speed_now": round(float(window[-1, 0]), 1),
            "actual": {f"+{5 * h}min": round(float(y[i, s, jj]), 1) for jj, h in enumerate(H)},
            "predicted": {m: {f"+{5 * h}min": round(float(v[jj]), 1) for jj, h in enumerate(H)}
                          for m, v in preds.items()},
        })
    (OUT / "samples.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["# Sample inputs for the 'Your Own Data' page", "",
             "Real 1-hour windows from the held-out test period (not used in training).",
             "Chosen by rule: within each scenario, the window whose 60-min change is closest to",
             "the scenario median. Upload a CSV, then set the sensor, day and step shown below.",
             "Speeds in mph; predictions are what the saved models output for these inputs.", ""]
    for r in rows:
        lines += [f"## {r['file']}", f"- Scenario: {r['rule']} ({r['matching_windows']:,} matching test windows)",
                  f"- Enter: sensor **{r['sensor']}**, day **{r['day_in_cycle']}**, step **{r['step_in_day']}**",
                  f"- Speed now: {r['speed_now']} mph",
                  "", "| | +5 min | +15 min | +30 min | +60 min |", "|---|---|---|---|---|",
                  "| **Actual** | " + " | ".join(str(v) for v in r["actual"].values()) + " |"]
        for m, v in r["predicted"].items():
            lines.append(f"| {m} | " + " | ".join(str(a) for a in v.values()) + " |")
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
