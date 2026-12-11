# Self-review

This review was done by the author (Claude Code) by reading the code, re-running
checks and inspecting outputs. **No Codex or other external reviewer was used**;
Codex was unavailable. "Verified" below means a command or test was actually run.

## 1. Structure

All required paths exist: CLAUDE.md, README.md, requirements.txt (+ requirements-lock.txt
from `pip freeze`), setup.ps1, run_pipeline.py, app.py, .gitignore, config/config.yaml,
data/{raw,interim,processed}, the src modules listed in the brief (plus
`src/data/loading.py` and `src/visualization/results_tables.py`), models/,
outputs/{figures,metrics,predictions}, the five reports, and the five test files
(+ conftest.py). `data/interim` is unused: no intermediate stage was needed.

## 2. Checks performed

| area | check | evidence |
|---|---|---|
| data files | Hub listing via API before download; SHA-256 vs repo metadata | `data/raw/download_manifest.json`; hashes equal (verified) |
| dims | T=16992, N=307, 3 channels | `test_raw_dimensions_and_channels` |
| channel meaning | selected by column name; value checks (speed mph range, occupancy ∈ [0, 1], integer flow, corr(speed, occ) < 0) | `test_series_to_tensor_selects_by_name_not_position`, `test_raw_dimensions_and_channels` |
| speed is the target | `targets()` reads channel `SPEED` (= "speed" by name) at t+h | `test_targets_are_future_speed`; `test_saved_predictions_equal_model_outputs` checks y == x[t+h, s, speed] |
| missing/invalid | zero speed kept; out-of-range → invalid; forward-fill uses past only | `test_zero_speed_is_not_missing...`, `test_forward_fill_uses_only_past` |
| split | raw-axis 70/15/15 before windowing; boundaries 11894 / 14443 | `test_split_is_chronological_and_contiguous` |
| label boundary | every target t+h of every window inside its own split; maximal window sets; counts | `test_all_targets_inside_own_split[*]`, `test_no_label_crosses_boundary...`, `test_window_accounting_counts` |
| horizon alignment | lag0 = value at t; targets at exactly t+1/3/6/12 | `test_lag0_is_value_at_prediction_time`, `test_targets_are_future_speed` |
| leakage, all features | all values after t replaced with noise → feature matrix bit-identical | `test_no_future_leakage_in_any_feature` (covers lags, summaries, phase, spatial) |
| train-only preprocessing | scaler and sensor encoding unchanged when val/test values change | `test_scaler_fitted_on_train_only`, `test_sensor_encoding_train_only` |
| sensor ID categorical | no integer ID feature; one-hot / encoding / embedding | `test_sensor_id_is_categorical_encoding`; code review of train.py |
| graph | ids in [0, 306]; reverse edges 0 (so direction unknown → symmetrized); units metres per card, kernel unit-invariant; mapping check on train data: connected 0.50 vs random 0.33 | `prep_meta.json` → `graph_validation`; `test_neighbour_weights_undirected_and_normalised` |
| models | shapes, save/load round-trip for Ridge, HGB, GRU; Ridge recovers a known linear model | `test_models.py` |
| metrics | hand-computed MAE/RMSE/R²/MAPE/WAPE; MAPE exclusion count | `test_metrics_known_values` |
| end-to-end | quick-dev pipeline runs, labelled QUICK-DEV, all 4 horizons | `test_pipeline_runs_and_labels_quickdev` |
| dashboard shows genuine predictions | saved npz = recomputation from saved models | quick-dev: test; FINAL: 50 random (t, s) pairs, max abs diff **0.0** for all 6 models (verified by command) |
| dashboard | loaders and `forecast_example` importable without Streamlit; all 5 pages opened in a browser and screenshotted, no errors | `test_dashboard_imports_and_loads`; manual browser check |
| docs vs code | README commands/flags exist (`--clean`, `--quick-dev`, `--no-gru`, `--steps`); every number in README/RESULTS/TECHNICAL_REPORT was taken from `results_tables.md` / CSVs | manual cross-check (see §3 items 8–10 for errors found this way) |

### Leakage audit, feature by feature

| feature | uses | verdict |
|---|---|---|
| speed/flow/occ lags | x[t−11 … t] standardized with train-only mean/std | safe |
| speed mean/std/min/deltas | raw speed x[t−11 … t] | safe |
| sensor mean/std speed | train steps [0, 11894) only | safe (val/test not used) |
| day/week phase | t mod 288, t mod 2016 | safe (index only) |
| neighbour speed | Σ_j W_ij x[t, j] at the same step t; W from static edge list | safe |
| Ridge feature scaling | 200k-window sample of **train** | safe |
| HGB early stopping | random 10 % of the train sample | no val/test contact; optimistic iteration choice only |
| GRU early stopping | fixed 200k val subset | val only; slightly favours GRU in val-based selection (disclosed) |

## 3. Problems found and fixed

1. `HfApi.dataset_info(files_metadata=True)` returned HTTP 500 → switched to
   `list_repo_tree(recursive=True)` with a `list_repo_files` fallback.
2. **`PEMS04_sensors.parquet` does not exist** (the brief expected it) → made optional,
   recorded in the manifest and docs; no sensor-ID or coordinate features are used.
3. `hf_hub_download` returned a `\\?\`-prefixed path that broke the manifest →
   manifest built from project-relative paths, SHA-256 added and compared with
   `metadata.json`.
4. **Windows path-length failure**: the project was first created inside a deep
   app-generated folder (207 chars). pyarrow and scikit-learn DLLs failed to load
   (WinError 206) even with `LongPathsEnabled=1` → project moved to
   `C:\Users\Lilish\projects\traffic-speed-forecasting`, venv rebuilt; documented
   in CLAUDE.md and README. An obsolete partial copy without a working venv remains in
   the old session folder; it was not deleted.
5. Inspection heuristic flagged the `timestep` column as a timestamp → now reports it
   as a step index and verifies it equals 0 … T−1.
6. Ridge selected α = 100, the edge of the original grid → grid extended to 1e5; it now
   selects 1e4 (interior).
7. HGB hit the 300-iteration cap → raised to 600 (still capped at 15/30/60 min, see §4).
8. Draft report said MAPE excluded 0 points → actually 45 per horizon (min test speed
   3.0 mph). Corrected.
9. Draft report said "2018-era, District 4". These facts are not in the files →
   removed from the report and the dashboard docstring.
10. Draft RESULTS said "about 30 sensors" had < 1 mph persistence error and that the
    spatial feature improved RMSE "at every horizon" → checked: 8 sensors; RMSE is
    marginally worse at 5 min. Corrected.
11. Dashboard: plot titles collided with the Plotly toolbar; residual log axis had
    unreadable ticks; worst-sensor table had no caption → fixed.
12. joblib/loky printed a traceback on every run (`wmic` missing on Windows 11) →
    pre-filled loky's core cache in `src/__init__.py`.
13. Dead code (unused import/variables in train.py and run_pipeline.py) removed.
14. The desktop preview tool launched the *previous project's* dashboard (from that
    folder's launch.json) on port 8501. Caught from the screenshot title. The project
    dashboard was then run directly on port 8502 for checking; both stray servers were
    stopped.

## 4. Unresolved risks / limitations

- **Test split used more than once.** A first full run printed test metrics. Config
  changes (items 6–7, plus HGB sample 600k → 1M) were decided from validation
  diagnostics during that run, then a clean rerun produced the FINAL numbers. The
  first run is archived (`outputs/metrics/archive_run1/`). Its conclusions are
  identical, and the GRU numbers are identical.
- Imputed ground truth (speed with zero flow, frozen runs); single test period, no
  confidence intervals or significance tests.
- Learned models are worse than persistence in persistent congestion at 15–60 min.
- Ridge is not a reliable improvement over persistence.
- HGB is iteration-capped at 3 horizons.
- Graph direction and distance units unverified; spatial feature effect negligible.
- No calendar; weekday and holiday effects only implicitly via the 2016-step phase.
- PeMS conditions of use not retrieved verbatim. The user should check them before
  publishing derived data.
- Historical benchmark only; no claim about live use or other countries.

## 5. Test and rerun results

- `python -m pytest -v`: **35 passed** (verified after the last code change).
- Clean full rerun (`run_pipeline.py --clean`), FINAL: all 5 steps ok, 1,060 s.
- Reproducibility rerun after the post-run cleanup (`--clean`, 1,072 s, all steps ok):
  every test and validation metric is **identical** to the previous FINAL run (max
  abs diff 0.0; previous copy in `outputs/metrics/archive_run2/`). The current
  `outputs/` reflect this run.

## 6. Addendum: interactive pages (Your Own Data, Video Speed)

- Added on user request after the benchmark. No benchmark model, metric or saved
  prediction was changed. FINAL artifacts are untouched; only new files and app pages
  were added.
- Problems found and fixed while adding them:
  1. `pip install ultralytics` upgraded numpy 1.26.4 → 2.2.6 (via opencv 5.1). Reverted;
     opencv pinned to 4.10.0.84 and numpy to 1.26.4 in `requirements-video.txt`;
     `pip check` clean.
  2. Missing runtime deps `imageio` and `lap` were installed explicitly (and pinned)
     instead of letting Ultralytics auto-install at runtime.
  3. Annotated boxes flickered because the detector missed the synthetic bus on every
     16th frame. Short gaps (≤ 3 frames) are now interpolated **for drawing only**;
     speed timing already interpolated crossings and was unaffected.
- Verified:
  - 11 new tests: own-data forecast equals saved predictions; speed-trap maths for
    known speeds, both directions, vertical lines, implausible flagging and config
    validation; the synthetic video end to end within 3 %.
  - Browser check of both pages: the demo video gives 36.1 / 54.3 km/h; the annotated
    H.264 video plays in the browser (1280×720, 2.8 s, no decode error); own-data
    predictions for sensor 27 at t = 16905 match the CLI (GRU 55.1, HGB-nospatial
    37.9 mph).
- Unresolved:
  - The video estimator has **no real-footage validation**.
  - User-entered distances are unchecked.
  - YOLOv8 AGPL-3.0 licence.
  - Own-data forecasts are only meaningful for detectors similar to PEMS04.
- Full suite after this change: see README (46 tests).

## 7. Addendum: external tests

- **PEMS08 zero-shot transfer** (no retraining). Mixed: slightly better than persistence
  at 5–15 min and slightly worse at 30–60 min on MAE; 10 % better RMSE and a much lower
  error in sudden changes; much worse in congestion. This confirms the generalization
  warning.
- **VS13 real video.** 5 held-out real clips scored 1.24 km/h MAE (1.8 %) with a
  distance calibrated on the dataset's train clips. The first run crashed in the summary
  step (a column was used before it was created). Fixed, raw timings are now saved before
  analysis, and the run was repeated end to end. Same 23 timings.
- **Samples.** Five rule-selected test windows with real outcomes, for the Your Own
  Data page.
- 5 new tests (`tests/test_external.py`), including a check that calibration never uses
  held-out clips.
- Open: one VS13 vehicle and site only; no test with a typed-in, measured distance; no
  in-domain PEMS08 model to compare against.
