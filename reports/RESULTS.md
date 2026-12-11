# Results: FINAL run (historical benchmark on PEMS04 test split)

Source files: `outputs/metrics/test_metrics.csv`, `val_metrics.csv`,
`test_condition_breakdown.csv`, `test_per_sensor_mae.csv` and `model_selection.json`,
all produced by `run_pipeline.py --clean` (run status: `outputs/metrics/run_status.json`,
total 1,060 s on a Ryzen 7 CPU). The tables were generated with
`python -m src.visualization.results_tables` (`outputs/metrics/results_tables.md`).
Speeds are in mph.

Test split: raw steps 14443–16991; 2,538 prediction times × 307 sensors = 779,166
windows per horizon. All targets are valid; MAPE excludes the 45 points per horizon
with actual speed < 5 mph.

## 1. Test MAE per horizon (lower is better)

| model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence (baseline) | 1.038 | 1.653 | 2.200 | 2.987 |
| moving average (1 h) | 1.879 | 2.215 | 2.632 | 3.327 |
| Ridge | 1.020 | 1.629 | 2.189 | 2.966 |
| HistGradientBoosting | 0.945 | 1.451 | 1.832 | 2.193 |
| HGB without spatial feature | 0.944 | 1.455 | 1.839 | 2.191 |
| **GRU** (val-selected at every horizon) | **0.938** | **1.428** | **1.797** | **2.164** |

## 2. Change in test MAE vs persistence (negative = better)

| model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| moving average | +80.9 % | +34.0 % | +19.7 % | +11.4 % |
| Ridge | −1.8 % | −1.4 % | −0.5 % | −0.7 % |
| HGB | −9.0 % | −12.2 % | −16.7 % | −26.6 % |
| HGB no spatial | −9.0 % | −11.9 % | −16.4 % | −26.7 % |
| GRU | −9.6 % | −13.6 % | −18.3 % | −27.5 % |

## 3. Other test metrics

RMSE

| model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence | 1.961 | 3.410 | 4.822 | 6.661 |
| moving average | 4.127 | 4.929 | 5.895 | 7.348 |
| Ridge | 1.888 | 3.229 | 4.454 | 5.816 |
| HGB | **1.777** | **2.921** | **3.805** | **4.498** |
| HGB no spatial | 1.777 | 2.933 | 3.833 | 4.514 |
| GRU | 1.795 | 3.013 | 3.981 | 4.816 |

R²

| model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence | 0.9497 | 0.8478 | 0.6956 | 0.4191 |
| moving average | 0.7771 | 0.6820 | 0.5451 | 0.2931 |
| Ridge | 0.9533 | 0.8635 | 0.7404 | 0.5571 |
| HGB | **0.9587** | **0.8883** | **0.8104** | **0.7351** |
| HGB no spatial | 0.9587 | 0.8874 | 0.8077 | 0.7332 |
| GRU | 0.9578 | 0.8812 | 0.7925 | 0.6963 |

MAPE (%, actual ≥ 5 mph) / WAPE (%)

| model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence | 1.91 / 1.64 | 3.21 / 2.62 | 4.49 / 3.48 | 6.44 / 4.73 |
| moving average | 3.95 / 2.97 | 4.74 / 3.51 | 5.75 / 4.17 | 7.45 / 5.26 |
| Ridge | 1.91 / 1.61 | 3.29 / 2.58 | 4.74 / 3.46 | 6.84 / 4.69 |
| HGB | 1.75 / 1.50 | 2.92 / 2.30 | 3.93 / 2.90 | 4.88 / 3.47 |
| HGB no spatial | 1.75 / 1.49 | 2.93 / 2.30 | 3.95 / 2.91 | 4.89 / 3.47 |
| GRU | 1.75 / 1.49 | 2.84 / 2.26 | 3.86 / 2.84 | 5.03 / 3.43 |

## 4. Validation (used for selection) vs test

Val MAE: persistence 0.981 / 1.542 / 2.027 / 2.718; HGB 0.891 / 1.359 / 1.714 / 2.073;
GRU 0.883 / 1.326 / 1.669 / 2.028; Ridge 0.964 / 1.526 / 2.045 / 2.782.

- Selected model by val MAE: **GRU at all four horizons**. On test it is also the
  lowest-MAE model at all four horizons. The selection held up on untouched test data.
- Ridge was *worse* than persistence on validation at 30 min (+0.9 %) and 60 min
  (+2.4 %), and only marginally better on test. **Ridge does not reliably beat
  persistence.**
- Selected hyper-parameters: Ridge α = 10,000 at every horizon (inside the grid
  1–100,000). HGB learning rate 0.1 at every horizon; it hit the 600-iteration cap at
  15/30/60 min. The GRU's best epoch was 13 of 15 (452 s of training).

## 5. Does the best model beat persistence?

**Yes, on untouched test data, at all four horizons.** The validation-selected GRU
lowers MAE by 9.6 % (5 min), 13.6 % (15 min), 18.3 % (30 min) and 27.5 % (60 min).
HGB is close behind on MAE and best on RMSE/R². In absolute terms the gains are
modest: 0.10 mph at 5 min and 0.82 mph at 60 min. These are point estimates from one
test period (~8.8 days) with no confidence intervals.

## 6. Error by traffic condition (test MAE)

Condition at prediction time *t*: congested = speed(t) < 50 mph; free-flow otherwise;
transition = |speed(t+h) − speed(t)| ≥ 10 mph. The transition label uses the future, so
it is diagnostic only.

| horizon | condition | n | persistence | Ridge | HGB | GRU |
|---|---|---|---|---|---|---|
| 5 min | free-flow | 730,078 | 0.870 | 0.854 | 0.801 | 0.792 |
| 5 min | congested | 44,288 | 2.336 | 2.390 | 2.142 | 2.134 |
| 5 min | transition | 4,800 | 14.666 | 13.625 | 11.810 | 12.199 |
| 30 min | free-flow | 717,571 | 1.409 | 1.429 | 1.248 | 1.167 |
| 30 min | congested | 31,590 | **3.368** | 5.156 | 4.838 | 4.115 |
| 30 min | transition | 30,005 | 19.880 | 17.248 | 12.634 | 14.406 |
| 60 min | free-flow | 706,972 | 1.644 | 1.790 | 1.434 | 1.296 |
| 60 min | congested | 24,300 | **3.679** | 8.254 | 6.123 | 6.088 |
| 60 min | transition | 47,894 | 22.469 | 17.640 | 11.407 | 12.991 |

(15-min rows: `outputs/metrics/results_tables.md`.)

Honest reading:
- **In windows that are already congested (and do not change by ≥ 10 mph), persistence
  is best from 15 min onward.** The learned models predict recovery toward typical
  speeds too early. At 60 min the GRU's MAE is 6.09 against 3.68 for persistence.
- The learned models' advantage comes from **free-flow** windows (the vast majority)
  and especially **transitions**. In transitions HGB cuts 60-min MAE from 22.5 to 11.4,
  but errors of 11–12 mph remain large: sudden breakdowns are only partly anticipated.
- These groups are defined partly by the outcome, so they explain where errors come
  from. They are not an operational rule.

## 7. Per-sensor

| horizon | model | sensors better than persistence | median sensor MAE | worst sensor MAE |
|---|---|---|---|---|
| 5 min | GRU | 298 / 307 | 0.887 | 5.812 |
| 5 min | HGB | 298 / 307 | 0.898 | 6.260 |
| 5 min | Ridge | 229 / 307 | 0.991 | 6.305 |
| 60 min | GRU | 302 / 307 | 1.944 | 7.763 |
| 60 min | HGB | 301 / 307 | 2.012 | 7.866 |
| 60 min | Ridge | 189 / 307 | 2.579 | 9.794 |

8 sensors have persistence MAE below 1 mph at 60 min (43 below 1.2 mph). Very flat
series like these are consistent with the frozen or imputed data described in
DATASET_ANALYSIS §6; that link was not tested sensor by sensor. Error is concentrated in a
small set of sensors with frequent congestion (worst ≈ 7.8 mph MAE at 60 min).

## 8. Spatial experiment

The graph-neighbour speed feature (enabled after the ID-mapping check) changes HGB test
MAE by +0.0002 / −0.004 / −0.008 / +0.002 mph at 5 / 15 / 30 / 60 min (spatial minus
no-spatial). RMSE is slightly lower with it at 15–60 min (e.g. 60 min: 4.498 vs 4.514)
and marginally higher at 5 min (1.7770 vs 1.7766). **The effect is negligible and
mixed.** It is reported as no meaningful
improvement, not as a win.

## 9. First full run (archived, for transparency)

A first full run used a smaller configuration (Ridge α grid up to 100, where it selected
the edge value; HGB 600k sample, ≤ 300 iterations). Its test MAEs were: GRU 0.938 /
1.428 / 1.797 / 2.164 (identical, same seed and config); HGB 0.948 / 1.463 / 1.864 /
2.249 (2.2485); Ridge 1.021 / 1.632 / 2.196 / 2.978 (`outputs/metrics/archive_run1/`). The
conclusions are unchanged.

## 10. Figures

`outputs/figures/test_horizon_comparison.png`, `test_actual_vs_pred.png`,
`test_residuals.png`, `test_error_distribution.png`, `test_per_sensor.png`,
`test_example_typical.png`, `test_example_largest_drop.png`.
