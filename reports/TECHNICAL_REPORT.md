# Technical report: traffic-speed forecasting on PEMS04

Status: results below are from the **final clean run** (`run_pipeline.py --clean`, label
`FINAL`). This is a **historical benchmark**: models are trained on the first 70 % of a
59-day Caltrans PeMS extract (the files record no dates or location metadata) and
evaluated on its last 15 %. It is
not a live forecasting system, and the results do not transfer to other road networks
(e.g. Algerian roads) without local data and re-validation.

## 1. Data provenance

- Source: Hugging Face `Davidham3/pems-stsgcn`, subset `PEMS04`. The file list was
  verified with `HfApi.list_repo_tree` before downloading; files were downloaded with
  `hf_hub_download(token=False)`. SHA-256 hashes match the repo's `metadata.json`
  (`data/raw/download_manifest.json`).
- Downloaded: `PEMS04_series.parquet`, `PEMS04_edges.parquet`, plus `README.md` and
  `metadata.json` for provenance. **`PEMS04_sensors.parquet` does not exist** on the Hub
  (the brief expected it). This is recorded and handled: there is no sensor-ID or
  coordinate metadata.
- Licensing: the packaging is Apache-2.0; the underlying data come from Caltrans PeMS.
  Raw files are not modified or redistributed (git-ignored). PeMS terms could not be
  retrieved verbatim; see DATASET_ANALYSIS.md §1.

## 2. Inspection summary (details: DATASET_ANALYSIS.md)

- Verified shape: T = 16,992 steps, N = 307 sensors, 3 named channels.
- Channel meaning is confirmed by name **and** by values: speed in mph (median 65.6),
  occupancy as a fraction in [0, 1], flow as integer counts per 5 min.
  corr(speed, occupancy) = −0.83.
- No NaN, no zero speed, no out-of-range values. The data is already gap-filled. Quirks:
  speed is reported at 82,935 points where flow = 0; 70 sensors have frozen runs of
  ≥ 1 h (longest ≈ 25.5 h). Some targets are therefore imputed values.
- `timestep` is a consecutive integer index, with no calendar. Daily (lag 288) and
  weekly (lag 2016) periodicity is confirmed by autocorrelation.
- Graph: 340 one-directional edges, 12 components, `cost` documented as metres.

## 3. Problem definition

For each sensor *s* and prediction time *t* (the last observed step):
- Inputs: speed, flow and occupancy of sensor *s* at steps t−11 … t (1 h); optional
  graph-neighbour speed at *t*; sensor identity; position of *t* in the 288- and
  2016-step cycles.
- Targets: **speed** of sensor *s* at t+1, t+3, t+6, t+12 (5, 15, 30, 60 min).
  The target was never changed. No future value of any channel is an input.

## 4. Splitting and leakage prevention

1. The **raw time axis** is split before windowing: train [0, 11894), val
   [11894, 14443), test [14443, 16992) (70/15/15).
2. A window with prediction time *t* belongs to split S = [s0, s1) only if all targets
   lie inside S: t+1 ≥ s0 and t+12 ≤ s1−1. Inputs must exist (t ≥ 11). Val/test inputs
   may reach back into the previous split, which is past data and legitimate.
3. Prediction times kept: train 11,871 (t = 11…11881), val 2,538 (t = 11893…14430),
   test 2,538 (t = 14442…16979). Each is multiplied by 307 sensors to give windows
   (train 3,644,397; val 779,166; test 779,166). Raw steps that cannot serve as
   prediction times: 23 in train (11 leading for history, 12 trailing because their
   targets would cross the boundary) and 11 in each of val and test (12 trailing,
   minus 1 gained because the window ending on the last step of the previous split is
   allowed). All horizons share the same windows, so horizons are directly comparable.
4. Fitted **on training steps only**: channel standardization, per-sensor speed
   mean/std encoding, Ridge feature scaling, and the graph-validation correlation test.
5. Hyper-parameters and the "selected model" are chosen on **validation MAE only**. The
   test split is used once per run in the `evaluate` step.
6. Tests enforce this (`tests/test_preprocessing.py`, `tests/test_features.py`). For
   example, every value after *t* is replaced with noise and all features are checked
   to be bit-identical.

## 5. Cleaning

Rules (`src/data/preprocessing.py`): speed outside [0, 100] mph, negative flow,
occupancy outside [0, 1], and NaN are invalid. Zero speed is **not** treated as
missing. Invalid inputs would be forward-filled (past only); invalid targets would be
masked out of training and metrics. **On PEMS04 no value triggered any rule**: 0
imputed, 0 masked. The PeMS-imputed points (§2) are kept, because the files do not flag
them reliably.

## 6. Features (`src/features/build_features.py`)

| group | features | leakage control |
|---|---|---|
| lags (36) | speed/flow/occupancy at t−11 … t, standardized with train-only mean/std | steps ≤ t |
| summary (6) | mean, std, min of the 12 raw speeds; changes over 1, 3 and 11 steps | steps ≤ t |
| sensor (2) | train-period mean and std of the sensor's speed | train steps only |
| phase (4) | sin/cos of (t mod 288) and (t mod 2016) | index only; no calendar |
| spatial (2) | Gaussian-weighted mean speed of graph neighbours at *t*; that minus own speed | same-time values only |

**Sensor identity is categorical everywhere**: one-hot in Ridge (via exact Gram
accumulation, never a dense matrix), the train-statistics encoding above in HGB (sklearn
HGB supports at most 255 categories, N = 307), and a learned 16-d embedding in the GRU.
No raw integer ID is ever a numeric feature.

**Spatial experiment** (run only after validating the graph): the direction is
undocumented and no reverse edges exist, so the graph is symmetrized. Units are metres
per the card but unverifiable, so the kernel exp(−(d/σ)²) with σ = std(cost) is
unit-invariant. The ID mapping was tested on train data: the median correlation of
connected sensors is 0.50 versus 0.33 for random pairs, so the feature was enabled. The
ablation `hgb_nospatial` drops the two spatial columns.

## 7. Models

All learned models predict Δ = speed(t+h) − speed(t) and add speed(t) back. Persistence
is therefore their natural zero point.

| model | details |
|---|---|
| persistence | ŷ(t+h) = speed(t) |
| moving average | ŷ(t+h) = mean of last 12 speeds |
| Ridge | exact normal equations over **all** 3.64 M training windows, accumulated in batches of 100k (memory: one 357×357 Gram matrix); sensor one-hot block; α per horizon from {1, 10, 1e2, 1e3, 1e4, 1e5} on val MAE |
| HGB | sklearn `HistGradientBoostingRegressor`, one per horizon, trained on a **seeded random sample of 1,000,000** training windows (indices saved in `models/hgb_train_sample_index.npy`); 63 leaves, min 50 samples/leaf, L2 1.0, ≤ 600 iterations, internal early stopping on a random 10 % of that training sample; learning rate {0.05, 0.1} on val MAE |
| HGB (no spatial) | identical, without the 2 spatial features (ablation) |
| GRU (optional) | torch CPU, 1-layer GRU(64) over the (12 × 3) standardized sequence, plus a 16-d sensor embedding and the 4 phase features, MLP head with 4 outputs; L1 loss; Adam 2e-3; 1M random train windows per epoch; ≤ 15 epochs; early stopping (patience 3) on MAE over a fixed 200k-window val subset; 8 threads. Trained in ≈ 30 s/epoch. Skipped automatically if torch is missing (`--no-gru` / `setup.ps1 -NoTorch`); the rest of the system works without it |

Seed 42 is used everywhere (`src/utils/reproducibility.py`). Two consecutive full runs
gave identical GRU training curves.

## 8. Evaluation protocol

- Metrics per horizon over all valid test windows: MAE, RMSE, R², WAPE = Σ|e| / Σ|y|,
  and MAPE computed only where actual speed ≥ 5 mph. The number of excluded points is
  stored (`mape_excluded`: 45 points per horizon on the PEMS04 test split; minimum test
  speed is 3.0 mph).
- Every model is compared with persistence: `MAE_vs_persistence_pct` = relative MAE
  change (negative = better).
- Breakdowns: per sensor, and by condition. *Congested* means speed(t) < 50 mph,
  *free-flow* means ≥ 50 mph, and *transition* means |speed(t+h) − speed(t)| ≥ 10 mph.
  The transition label uses the future, so it is a diagnostic grouping only, never a
  feature.
- Figures: `outputs/figures/test_*.png`. Predictions: `outputs/predictions/test_predictions.npz`.

## 9. Results (test split, FINAL run)

Full tables, per-condition and per-sensor results: **RESULTS.md**.

| test MAE (mph) | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence | 1.038 | 1.653 | 2.200 | 2.987 |
| moving average | 1.879 | 2.215 | 2.632 | 3.327 |
| Ridge | 1.020 | 1.629 | 2.189 | 2.966 |
| HGB | 0.945 | 1.451 | 1.832 | 2.193 |
| HGB, no spatial | 0.944 | 1.455 | 1.839 | 2.191 |
| GRU (val-selected) | **0.938** | **1.428** | **1.797** | **2.164** |
| GRU vs persistence | −9.6 % | −13.6 % | −18.3 % | −27.5 % |

Test RMSE / R² at 60 min: persistence 6.661 / 0.419; HGB **4.498 / 0.735**; GRU 4.816 /
0.696; Ridge 5.816 / 0.557.

Findings:
1. The validation-selected GRU beats persistence on untouched test data at every
   horizon. HGB is a close second on MAE and the best model on RMSE/R². Gains grow with
   horizon, but in absolute terms they are below 1 mph MAE.
2. Ridge is essentially persistence-level (and worse than persistence on validation at
   30/60 min). A linear model of the speed change cannot use the nonlinear daily
   structure.
3. The moving-average baseline is worse than persistence at every horizon.
4. When traffic is congested at *t* and stays within 10 mph, persistence beats all
   learned models from 15 min onward (60 min: 3.68 vs GRU 6.09). The learned models
   revert to typical speeds too early. Their gains come from free-flow and from
   transitions, where errors of 11–13 mph at 60 min nevertheless remain.
5. The spatial neighbour feature has a negligible, mixed effect.

## 10. Limitations

- **Historical benchmark, single network and period.** 59 days of one PeMS extract; the
  test period is the last ≈ 8.85 days. No seasonality, incidents, weather or holidays
  are modelled. Nothing here is validated for other countries (e.g. Algeria), other
  sensor types or live deployment.
- **Imputed ground truth.** PeMS has already filled gaps; some targets (frozen runs,
  speed with zero flow) are imputed, which inflates apparent accuracy on those points
  and makes persistence look strong there.
- **One test period, no confidence intervals.** Differences of a few hundredths of an
  mph (e.g. spatial vs no-spatial HGB) are within what a different period could
  reverse. No significance testing was done.
- The test split was evaluated twice: a first full run, then the clean final rerun
  after validation-driven config changes (Ridge α grid edge, HGB iteration cap,
  larger HGB sample). Those changes were decided from validation diagnostics, but the
  first run's test numbers had been printed by the time the rerun started. Both are
  archived (`outputs/metrics/archive_run1/`) and reported in SELF_REVIEW.md.
- HGB reaches its 600-iteration cap at 15/30/60 min; more iterations might help
  slightly. Its internal early-stopping set is a random 10 % of the training sample.
  Overlapping windows make that set optimistic, which affects only the iteration count
  (val/test are untouched).
- The GRU's early stopping and the cross-model selection both use the validation split,
  which slightly favours the GRU in selection. Its test result confirms the ranking.
- Congestion persistence: learned models under-predict persistent congestion (§9).
- No calendar: daily/weekly phase is used, but holidays and weekday identity are unknown.
- Graph direction and distance units are unverifiable, and no coordinates exist.
- Not compared with published graph neural network baselines (e.g. STSGCN), which
  report flow (not speed) metrics on PEMS04 under different protocols. Numbers are
  not comparable.

## 11. Interactive extensions (added after the benchmark; do not change any result above)

**Your Own Data** (`src/models/custom_input.py`, dashboard page)
- Input: 12 × (speed mph, flow veh/5 min, occupancy 0–1) for one sensor, the sensor ID,
  and the position of the last reading in the 7 × 288-step cycle.
- The window is placed at a virtual time index with that cycle position and passed
  through the **same `FeatureBuilder`**, without the spatial block, so features are
  identical to training.
- Usable models: persistence, moving average, `hgb_nospatial`, GRU. Ridge and spatial HGB
  need neighbouring sensors' speeds and are not offered.
- Check: real test windows entered this way reproduce the pipeline's saved test
  predictions (max abs difference 7.6e-6 mph; `test_custom_forecast_reproduces_saved_test_predictions`).
- Inputs outside the physical limits are rejected; inputs outside the PEMS04 training
  range get an extrapolation warning.

**Video Speed** (`src/vision/vehicle_speed.py`, dashboard page). A separate problem:
estimating *per-vehicle* speed from a fixed-camera video. It is not related to the
PEMS04 models.
- Detection: Ultralytics YOLOv8n, pretrained on COCO, CPU, classes car / motorcycle /
  bus / truck; weights saved in `models/vision/`; analytics disabled. Tracking: ByteTrack.
- Speed trap: the user places lines A and B across the road and enters the real
  distance between them along the road. For each track, the bottom-centre of the box
  (the road contact point) is timed crossing A and B, with linear interpolation between
  frames. Speed = distance / Δt. Values above 250 km/h or from crossings fewer than 2
  frames apart are flagged as implausible, not hidden.
- Verification (`src/vision/synthetic.py`, `test_synthetic_video_end_to_end`): a bus
  sprite moved at exactly 6 and 9 px/frame (30 fps, lines 360 px apart, 20 m), so
  expected 36.0 and 54.0 km/h. Measured: 36.14 and 54.35 km/h (+0.4 %, +0.6 %), with
  correct directions. The detector misses the sprite on about every 16th frame; this
  does not affect timing (interpolation), and boxes are interpolated for drawing only.
- **Not validated on real footage.** Accuracy there depends mainly on the entered
  distance (error is proportional), lines lying on the road plane, camera stability,
  occlusion and ID switches. YOLOv8 is AGPL-3.0.
- Dependencies: optional `requirements-video.txt`. numpy is kept at 1.26.4 (a plain
  ultralytics install pulled opencv 5 and numpy 2; reverted and pinned to opencv 4.10).
