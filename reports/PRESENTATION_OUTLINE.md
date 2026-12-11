# Presentation outline (≈ 7 min + 4 min demo)

1. **Problem (30 s).** Predict freeway *speed* 5–60 min ahead from the last hour of
   speed, flow and occupancy. Useful for traveller information and ramp/incident
   management.
2. **Data (60 s).** PEMS04: 307 detectors, 16,992 × 5-min steps (59 days), Caltrans
   PeMS via the STSGCN benchmark on Hugging Face. Channels were verified by name *and*
   value (speed mph, occupancy fraction, flow counts).
   Honest quirks: the data is already gap-filled, speed is reported with zero flow,
   frozen sensors exist, there are no dates, no coordinates, and the sensors file the
   brief expected is missing.
3. **Evaluation design (60 s).** Split 70/15/15 on raw time before windowing; targets
   never cross a split; train-only scaling; selection on validation, test once. Every
   model is compared to persistence. Leakage is tested automatically (future
   perturbation leaves features unchanged).
4. **Models (45 s).** Persistence, moving average, Ridge (exact on 3.6 M windows), HGB
   (1 M sample), GRU on CPU (≈ 30 s/epoch). Sensor ID is categorical in every model.
5. **Results (90 s).** Test MAE at 60 min: persistence 2.99 → GRU 2.16 (−27.5 %), HGB
   2.19 with the best R² (0.735). At 5 min the gain is −9.6 %. Ridge ≈ persistence;
   moving average is worse.
6. **Where it fails (60 s).** In persistent congestion, persistence wins at 15–60 min
   (models expect recovery too early). Sudden breakdowns still give 11–13 mph errors.
   The spatial feature adds nothing measurable.
7. **Limits and next steps (45 s).** Historical benchmark, one network and period, no
   confidence intervals, imputed ground truth. Not valid for Algerian roads without
   local data. Next: congestion-aware loss/weighting, multi-period backtests, graph
   models, local data collection.

## Dashboard demo script (≈ 4 min)

Start: `.\.venv\Scripts\streamlit.exe run app.py` → http://localhost:8501

1. **Overview** (30 s): point to the banner "Historical benchmark ... not live
   traffic". Show T / N / interval / edges, the split table (raw-step ranges, 779,166
   test windows) and the MAE table (GRU highlighted).
2. **Traffic Explorer** (30 s): sensor 0, default last week. The daily speed dips and
   flow cycles are visible; the dashed lines mark the val/test boundaries.
3. **Forecasting** (60 s): sensor 27, horizon 60 min, move the slider to t ≈ 16905
   (a real breakdown in the test period). The black line is history and the dotted
   line the actual future. Persistence stays flat, HGB drops toward 44 mph and the
   GRU only to ~55 mph, while the actual speed falls to ~22 mph. Read the error table.
   Message: models anticipate part of a breakdown, not all of it.
4. **Model Evaluation** (45 s): MAE-by-horizon chart, then switch the metric to R².
   Pick 60 min / HGB. Show the scatter and residuals, then the condition bars: point
   out that **persistence wins in congestion**. Show the per-sensor histogram: better
   on ~300 of 307 sensors.
5. **Your Own Data** (30 s): the default example (sensor 27, t = 16905). The GRU predicts
   55 mph and HGB 38 mph in 60 min; the actual was 22 mph. Edit a value to show the
   forecast updating live.
6. **Video Speed** (45 s): click "Use synthetic demo video", then "Measure vehicle
   speeds". It measures 36.1 and 54.3 km/h for buses that truly move at 36 and 54 km/h.
   Play the annotated video. Say clearly: it is verified only on synthetic footage, and
   on real video the entered line distance drives accuracy.
7. **Network View** (15 s): 12 components. The layout is force-directed and **not a
   map** (no coordinates in the data). Colour by test MAE to show error hot spots.
