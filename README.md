# Traffic Speed Forecasting (PEMS04)

> **Team hackathon project.** Built in one day (8:00–15:30) at the *AI Hackathon: Traffic Speed Estimation*, University Center of Illizi, Algeria (19 November 2026, four days after NASA Space Apps), by a team of 5: me (team lead) and four first-year computer science students. We had no prior machine-learning experience, so we built on a pre-trained model and simple, well-tested statistics, with AI-assisted development. The pipeline was cleaned up and documented after the event.

Forecasts the **future speed** of 307 freeway detectors 5, 15, 30 and 60 minutes ahead
from the previous hour of speed, flow and occupancy. It covers the full pipeline:
verified download, data inspection, leakage-safe chronological evaluation, baselines,
Ridge / gradient boosting / GRU models, and a Streamlit dashboard of saved results.

> **Historical benchmark, not live prediction.** All numbers come from a held-out
> period of a 59-day Caltrans PeMS extract. Nothing here has been validated for other
> road networks (e.g. Algerian roads), other sensors, or real-time use.

## Problem

- Input per sensor and prediction time *t*: speed, flow and occupancy at t−11 … t
  (12 × 5 min), sensor identity (categorical), daily/weekly phase of *t*, and an
  optional graph-neighbour speed at *t*.
- Target: **speed** at t+1, t+3, t+6, t+12 steps (5/15/30/60 min). Only past values
  are used as inputs.

## Data source and attribution

- Hugging Face dataset [`Davidham3/pems-stsgcn`](https://huggingface.co/datasets/Davidham3/pems-stsgcn),
  subset `PEMS04`. Parquet packaging (Apache-2.0) of the benchmark released with
  STSGCN (Song et al., AAAI 2020, github.com/Davidham3/STSGCN).
- Original data: **Caltrans Performance Measurement System (PeMS)**, California
  Department of Transportation.
- Files used: `PEMS04/PEMS04_series.parquet` (16,992 × 307 × {flow, occupancy, speed})
  and `PEMS04/PEMS04_edges.parquet` (340 edges). `PEMS04_sensors.parquet` **does not
  exist** on the Hub, so there are no sensor IDs or coordinates.
- Raw data is downloaded into `data/raw/` unchanged. It is **not redistributed**
  (git-ignored). Check the PeMS / Caltrans conditions of use before sharing derived
  data (see `reports/DATASET_ANALYSIS.md` §1).

## Project structure

```
run_pipeline.py            main pipeline: download -> inspect -> prepare -> train -> evaluate
app.py                     Streamlit dashboard of the saved forecasting results
speed_app.py               "AI Video Speed Trap" page (vehicle speed from video)
start_speed_trap.bat       double-click launcher for speed_app.py (Windows)
setup.ps1                  creates .venv and installs the requirements
requirements*.txt          core, pinned (lock) and optional video dependencies
config/config.yaml         every parameter (split, horizons, models, quick-dev)
src/data/                  download.py, loading.py, inspection.py, preprocessing.py
src/features/              build_features.py
src/models/                baselines.py, train.py, evaluate.py, predict.py, custom_input.py
src/vision/                vehicle_speed.py (detect, track, speed trap), synthetic.py (test video)
src/visualization/         plots.py, results_tables.py
src/tools/                 one-off scripts: demo clips, forecast samples, PEMS08 transfer test, video checks
src/utils/                 config.py, reproducibility.py
src/*.py                   older flat modules from the hackathon day, still used by predict.py and tests/verify.py
samples/your_own_data/     small example CSVs to try the custom-input forecast
outputs/figures|plots|metrics   saved charts and result tables
reports/                   DATASET_ANALYSIS, TECHNICAL_REPORT, RESULTS, PRESENTATION_OUTLINE, SELF_REVIEW
tests/                     pytest suite (57 tests)
data/, models/             created locally by setup.ps1 / run_pipeline.py (not in the repository)
```

## Setup (Windows, PowerShell, CPU only)

Keep the project at a **short path** (e.g. `C:\Users\<you>\projects\traffic-speed-forecasting`).
Very deep paths break pyarrow/scikit-learn DLL loading (WinError 206).

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Creates `.venv` inside the project with Python 3.11 and installs the requirements, torch
2.5.1 (CPU wheel) and the optional video-page packages (`requirements-video.txt`:
ultralytics, opencv, torchvision CPU). `-NoVideo` skips the video packages; `-NoTorch` skips
torch, which also disables the GRU and the video page. Everything else still works.

## Run the pipeline

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --clean
```

The full run takes ≈ 18 min on a Ryzen 7 (GRU ≈ 7.5 min, HGB ≈ 8 min). Useful options:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --quick-dev
```

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --no-gru --steps prepare,train,evaluate
```

`--quick-dev` uses 3,000 steps × 40 sensors and few iterations. It writes only to
`*_quickdev` folders and labels everything `QUICK-DEV (not final)`.

Single historical prediction from saved models:

```powershell
.\.venv\Scripts\python.exe -m src.models.predict --sensor 27 --t 16905
```

## Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Then open http://localhost:8501. Pages: Overview, Traffic Explorer, Forecasting
(sensor + horizon → saved prediction, history and actual future), Model Evaluation,
and Network View (force-directed graph; no coordinates exist, so no map). These
pages only read saved artifacts and never retrain.

Two interactive pages:

- **Your Own Data**: enter or upload (CSV) 12 five-minute readings of speed, flow and
  occupancy for one sensor, then get the predicted speed 5/15/30/60 min later. It uses
  the trained GRU, HGB without the spatial feature, and the two baselines. Ridge and
  spatial HGB need neighbouring sensors, so they aren't used. Starting from a real test
  example also shows the actual outcome. A real test window entered here reproduces the
  pipeline's saved predictions (tested).
- **Video Speed**: upload a road video from a fixed camera, place two lines across the
  road and enter the real distance between them in metres. Each car, motorcycle, bus and
  truck is detected (pretrained YOLOv8n, CPU), tracked and timed between the lines. You
  get a table of speeds (km/h and mph), an annotated video and a CSV.
  - **Accuracy depends on the distance you enter.** On a synthetic video with known
    speeds it measured 36.1 / 54.3 km/h for 36.0 / 54.0. On **real footage** (VS13
    dataset, 5 held-out clips, speeds from a speed meter) the average error was
    **1.2 km/h (1.8 %)**, but there the line distance was calibrated from other clips'
    known speeds rather than measured (`reports/EXTERNAL_TESTS.md`).
  - It is independent of the PEMS04 models.
  - YOLOv8 is AGPL-3.0; check the licence before commercial use. Ultralytics analytics
    are switched off.
  - The "Use synthetic demo video" button works without your own footage.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

46 tests cover data dimensions and channel mapping, cleaning, split boundaries, horizon
alignment, leakage, train-only preprocessing, features, model save/load, metrics, an
end-to-end quick-dev run, the check that saved predictions equal model outputs, the
dashboard loaders, the own-data forecast (equal to saved predictions), the speed-trap maths
and a synthetic-video end-to-end check.

## Method

- **Split:** chronological 70/15/15 on the raw time axis *before* windowing (train
  steps 0–11893, val 11894–14442, test 14443–16991). A window belongs to a split only
  if all its targets are inside it. Scalers and encodings are fitted on train only.
  Selection uses validation only; test is evaluated once per run.
- **Models:** persistence; 1-h moving average; Ridge (exact, all 3.64 M train windows,
  one-hot sensor); HistGradientBoosting (1 M-window seeded sample); GRU (torch CPU,
  sensor embedding). Learned models predict the change from the current speed.
- **Metrics:** MAE, RMSE, R², MAPE (actual ≥ 5 mph only), WAPE, per horizon and vs
  persistence, plus per-sensor and per-condition breakdowns.

## Final measured results (test split, FINAL run)

| test MAE, mph | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence | 1.038 | 1.653 | 2.200 | 2.987 |
| moving average | 1.879 | 2.215 | 2.632 | 3.327 |
| Ridge | 1.020 | 1.629 | 2.189 | 2.966 |
| HistGradientBoosting | 0.945 | 1.451 | 1.832 | 2.193 |
| GRU (validation-selected) | **0.938** | **1.428** | **1.797** | **2.164** |
| GRU vs persistence | −9.6 % | −13.6 % | −18.3 % | −27.5 % |

- The validation-selected GRU beats persistence on the untouched test split at every
  horizon. HGB is best on RMSE/R² (60 min: R² 0.735 vs persistence 0.419).
- Ridge is only marginally better than persistence on test and worse on validation at
  30/60 min.
- When traffic is already congested, persistence is better than every learned model
  at 15–60 min.

Details: [`reports/RESULTS.md`](reports/RESULTS.md).

## Limitations

- One network, one 59-day period, one ~8.85-day test window; no confidence intervals.
- PeMS data is already imputed (speed reported with zero flow, frozen runs), so some
  targets are imputed values.
- No calendar dates; weekday identity and holidays are unknown (only the daily/weekly
  phase is used).
- Graph direction and distance units can't be verified; there are no coordinates.
- Absolute gains are below 1 mph MAE. Sudden breakdowns remain hard (11–13 mph MAE
  at 60 min in transitions).
- Not a live system, and not transferable to other countries without new data and
  validation. **Tested:** applied unchanged to another PeMS network (PEMS08), the models
  were no better than persistence on average error at 30–60 min and much worse in
  congestion (`reports/EXTERNAL_TESTS.md`).

External tests (PEMS08 transfer, VS13 real video, sample CSVs): `reports/EXTERNAL_TESTS.md`.

Reports: `reports/DATASET_ANALYSIS.md`, `TECHNICAL_REPORT.md`, `RESULTS.md`,
`PRESENTATION_OUTLINE.md`, `SELF_REVIEW.md`.
