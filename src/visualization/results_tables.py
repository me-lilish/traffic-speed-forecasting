"""Print markdown result tables straight from saved metric files (used to write RESULTS.md).

Run:  .venv\\Scripts\\python.exe -m src.visualization.results_tables [--quick-dev]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config


def md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in r.values]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick-dev", action="store_true")
    a = ap.parse_args()
    cfg = load_config(quick_dev=a.quick_dev)
    m = PROJECT_ROOT / cfg["paths"]["metrics"]
    test = pd.read_csv(m / "test_metrics.csv")
    val = pd.read_csv(m / "val_metrics.csv")
    sel = json.loads((m / "model_selection.json").read_text(encoding="utf-8"))
    print(f"## label: {test.label.iloc[0]}\n")
    for name, df in (("TEST", test), ("VAL", val)):
        for met in ("MAE", "RMSE", "R2", "MAPE", "WAPE", "MAE_vs_persistence_pct"):
            p = df.pivot(index="model", columns="minutes", values=met)
            p.columns = [f"{c} min" for c in p.columns]
            p = p.reset_index()
            print(f"### {name} {met}\n\n{md(p, '{:.4f}' if met == 'R2' else '{:.3f}')}\n")
    print("### selected by val MAE:", sel["selected_by_val_MAE"])
    print("### ridge alphas:", sel["ridge"]["selected_alpha"])
    for k in ("hgb", "hgb_nospatial"):
        if k in sel:
            print(f"### {k} selection:", json.dumps(sel[k]["by_horizon_lr"]))
    if "gru" in sel and "history" in sel["gru"]:
        print("### gru best epoch:", sel["gru"]["best_epoch"], "of", len(sel["gru"]["history"]),
              "seconds", sel["gru"]["seconds"])
    cond = pd.read_csv(m / "test_condition_breakdown.csv")
    piv = cond.pivot_table(index=["horizon", "condition"], columns="model", values="MAE").reset_index()
    n = cond.groupby(["horizon", "condition"]).n.first().reset_index()
    print(f"\n### condition MAE\n\n{md(piv.merge(n, on=['horizon', 'condition']))}\n")
    ps = pd.read_csv(m / "test_per_sensor_mae.csv")
    rows = []
    for h, g in ps.groupby("horizon"):
        p = g.pivot(index="sensor", columns="model", values="MAE")
        for mdl in p.columns:
            if mdl == "persistence":
                continue
            rows.append({"horizon": h, "model": mdl,
                         "sensors_better_than_persistence": int((p[mdl] < p["persistence"]).sum()),
                         "of": int(p[mdl].notna().sum()),
                         "median_sensor_MAE": float(p[mdl].median()),
                         "worst_sensor_MAE": float(p[mdl].max())})
    print(f"### per-sensor\n\n{md(pd.DataFrame(rows))}\n")


if __name__ == "__main__":
    main()
