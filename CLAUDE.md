# CLAUDE.md -- project instructions

Traffic-SPEED forecasting on PEMS04 (Hugging Face `Davidham3/pems-stsgcn`, subset `PEMS04`).
Target = FUTURE SPEED ONLY at horizons 1/3/6/12 steps (5/15/30/60 min) from 12 past steps of
speed, flow and occupancy. Historical benchmark, not live prediction.

## Environment (Windows, CPU only)
- Always use the project venv: `.\.venv\Scripts\python.exe` (create with `.\setup.ps1`;
  `-NoTorch` skips the optional GRU dependency).
- Keep the project at a SHORT path. pyarrow / scikit-learn DLLs fail to load
  (WinError 206) when the absolute path of `.venv\Lib\site-packages\...` exceeds ~260 chars.
- pip: use `--progress-bar off` (installs can look stalled otherwise).
- Codex is not available; do not use it.

## Commands
```powershell
.\.venv\Scripts\python.exe run_pipeline.py                 # full FINAL run (~see README for time)
.\.venv\Scripts\python.exe run_pipeline.py --quick-dev     # smoke run -> *_quickdev folders
.\.venv\Scripts\python.exe run_pipeline.py --clean --steps prepare,train,evaluate
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\streamlit.exe run app.py
```

## Architecture
```
config/config.yaml           all parameters (paths, split, horizons, models, quick_dev)
src/utils/config.py          load_config(quick_dev) -> suffixes output dirs with _quickdev
src/data/download.py         verifies Hub listing, hf_hub_download (token=False), manifest+sha256
src/data/loading.py          parquet -> (T, N, C) tensor, channels BY NAME, order (speed, flow, occupancy)
src/data/inspection.py       dataset_summary.json + dataset figures
src/data/preprocessing.py    cleaning, chronological split, window_times, train-only scaler/encoding
src/features/build_features.py  FeatureBuilder: lags, summaries, sensor encoding, phase, spatial
src/models/baselines.py      persistence, moving average
src/models/train.py          RidgeForecaster (batched normal equations), HGBForecaster, GRUForecaster
src/models/evaluate.py       metrics (MAE/RMSE/R2/MAPE/WAPE), per-sensor, condition breakdowns
src/models/predict.py        Predictor: recompute predictions from saved artifacts
src/visualization/plots.py   matplotlib report figures
run_pipeline.py              orchestration: download, inspect, prepare, train, evaluate
app.py                       Streamlit dashboard (reads saved artifacts only)
src/models/custom_input.py   forecast from a user-entered 1-h window (same FeatureBuilder; no spatial)
src/vision/vehicle_speed.py  video page: YOLOv8n detect + ByteTrack + two-line speed trap
src/vision/synthetic.py      synthetic video with known speeds (tests + demo button)
```
Video page deps are optional (`requirements-video.txt`, installed by setup.ps1 unless -NoVideo).
Keep numpy==1.26.4: plain `pip install ultralytics` pulls opencv 5 + numpy 2 -- pin opencv 4.10.
Ultralytics analytics are disabled in `load_detector` (settings sync=False).

## Invariants (do not break; covered by tests)
1. Split the RAW time axis 70/15/15 BEFORE windowing. A window (prediction time t) belongs to
   a split only if every target t+h (h<=12) is inside it. Val/test inputs may use earlier steps.
2. Features use only steps <= t. Scaler, sensor encoding and graph validation use TRAIN steps only.
3. Sensor id is categorical: one-hot in Ridge, train-only mean/std encoding in HGB, embedding in GRU.
4. Models select hyper-parameters on validation only; test is evaluated once in `evaluate`.
5. Every result file carries a label; quick-dev never writes to final folders.
6. Raw files in data/raw are never modified and not redistributed (git-ignored).
7. No invented calendar dates: time is a step index; only the 288-step daily period is used.
8. The video page is a separate per-vehicle estimator. Real-footage evidence is limited to
   VS13 (one car, one site, 5 held-out clips, CALIBRATED line distance): never present it as
   validated for typed-in distances, night, rain or dense traffic.
9. External tests live in src/tools/ (transfer_pems08, vs13_validation, make_forecast_samples)
   and reports/EXTERNAL_TESTS.md; they never retrain or tune the benchmark models.

## Data facts (verified, see reports/DATASET_ANALYSIS.md)
- Hub has only `PEMS04_series.parquet` and `PEMS04_edges.parquet` for PEMS04 (no sensors file).
- Series columns `flow`, `occupancy`, `speed` are list<double>[307] per row; 16,992 rows.
- Edges: `from_id`, `to_id`, `cost` (metres per dataset card); 340 edges.
