# External tests (added after the benchmark)

Three tests beyond the original PEMS04 benchmark, all reproducible from the project:

| test | question | script | outputs |
|---|---|---|---|
| A. PEMS08 transfer | Do the PEMS04-trained models work on a road network they never saw? | `python -m src.tools.transfer_pems08` | `outputs/metrics/transfer_pems08_*` |
| B. VS13 real video | How accurate is the video speed trap on real footage with true speeds? | `python -m src.tools.vs13_validation data/raw/vs13/CitroenC4Picasso` | `outputs/metrics/vs13_*` |
| C. Sample inputs | Ready-made CSVs for the "Your Own Data" page, with real outcomes | `python -m src.tools.make_forecast_samples` | `samples/your_own_data/` |

No model was retrained or tuned for any of these tests.

## A. PEMS08 zero-shot transfer

**Data.** `PEMS08/PEMS08_series.parquet` (11,956,120 B) and `PEMS08_edges.parquet` (4,459 B) from the same
Hugging Face dataset (`Davidham3/pems-stsgcn`); SHA-256 equal to the repo's `metadata.json`.
17,856 steps × 170 sensors × (flow, occupancy, speed), 62 days, 295 edges; no NaN, no invalid
values; speed median 64.9 mph; daily/weekly autocorrelation 0.77 / 0.84 (lags 288 / 2016).
PEMS08 flow reaches 1,147 vehicles / 5 min, above PEMS04's maximum of 919 (extrapolation).

**Protocol.**
- PEMS08 is split 70/15/15 on its own time axis, and only its test windows are scored:
  2,668 prediction times × 170 sensors = 453,560 windows per horizon.
- The PEMS04 training scaler is used, since that is what the models expect.
- PEMS08 sensors are new to the models:
  - HGB's sensor encoding is computed from PEMS08's **train part only**;
  - the GRU uses the **mean** of its PEMS04 sensor embeddings;
  - Ridge uses the mean of its sensor weights.
- Spatial HGB uses PEMS08's own graph.
- Neither file records real start times, so the daily/weekly cycle features may be
  misaligned between the two networks.

**Results (test MAE, mph; change vs persistence in brackets).**

| model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| persistence | 0.818 | 1.306 | 1.703 | 2.232 |
| moving average | 1.427 (+74 %) | 1.669 (+28 %) | 1.960 (+15 %) | 2.436 (+9 %) |
| Ridge (mean sensor) | 0.827 (+1.0 %) | 1.341 (+2.7 %) | 1.790 (+5.1 %) | 2.394 (+7.2 %) |
| HGB | 0.793 (−3.0 %) | 1.303 (−0.2 %) | 1.742 (+2.3 %) | 2.252 (+0.9 %) |
| HGB, no spatial | 0.788 (−3.7 %) | 1.297 (−0.7 %) | 1.750 (+2.7 %) | 2.251 (+0.8 %) |
| GRU (mean embedding) | 0.799 (−2.4 %) | 1.290 (−1.2 %) | 1.749 (+2.7 %) | 2.345 (+5.1 %) |

RMSE at 60 min: persistence 5.149, HGB 4.622 (−10 %), HGB no-spatial 4.612, GRU 5.001, Ridge 4.660.
R² at 60 min: persistence 0.469, HGB 0.572, GRU 0.499.

By condition at 60 min (MAE, mph):

| condition | windows | persistence | HGB | GRU |
|---|---|---|---|---|
| free-flow | 424,149 | **1.37** | 1.58 | 1.55 |
| congested | 10,595 | **3.81** | 9.21 | 13.65 |
| sudden change (≥ 10 mph) | 18,816 | 20.70 | **13.51** | 13.99 |

**Reading.**
- **The models do not transfer cleanly.** On average error they are only slightly better
  than persistence at 5–15 min, and slightly *worse* at 30–60 min.
- They still cut big misses: RMSE drops 10 % for HGB, and error in sudden changes falls
  from 20.7 to 13.5 mph.
- But they are worse in normal free-flow and much worse in congestion. The GRU, which
  relies most on sensor identity (an embedding with no PEMS08 counterpart), degrades most.
- This is the concrete evidence behind the README's warning. A new network, let alone
  another country, needs its own training data and validation.

## C. Sample inputs for "Your Own Data"

`samples/your_own_data/` has five real one-hour windows from the PEMS04 **test** period:
free_flow, slowdown, breakdown, recovery and lasting_jam. Each one is the window closest
to the median 60-minute change of its scenario, a fixed rule, not hand-picked.
`README.md` there gives the sensor, day and step to enter, the actual future speeds, and
the saved models' predictions.

Examples:
- **breakdown:** 73.2 → 38.9 mph in 60 min. GRU 48.3, HGB 43.4, persistence 73.2.
- **lasting_jam:** stays near 24 mph. Persistence is closest; the GRU predicts 30.2.

The CSVs hold a few derived PeMS readings. Keep them with the project; don't publish them
separately without checking the PeMS terms.

## B. VS13 real-video validation

**Data.** VS13 (S. Djukanović, N. Bulatović, I. Čavor, "A dataset for audio-video based
vehicle speed estimation", TELFOR 2022; https://slobodan.ucg.ac.me/science/vs13).
- Subset used: Citroën C4 Picasso, 23 clips of 10 s each, 1920×1080, 29.97 fps, true
  speeds 35–101 km/h held by cruise control.
- Each clip comes with a ground-truth file: `<speed km/h> <pass-by time s>`.
- The archive (854,718,222 B) is the user's own download, extracted with a path-traversal
  check into `data/raw/vs13/` (git-ignored, not redistributed).
- The dataset page states no explicit licence. Cite the paper if used.

**Setup.**
- The car drives toward a roadside camera, so its road-contact point moves down the image.
- Two horizontal lines were placed before looking at any result: A at 72 % and B at 88 %
  of frame height, both on the road surface.
- Detector settings were unchanged: YOLOv8n, ByteTrack, confidence 0.25, every frame.

**Protocol.** The road has no marked distance and the camera isn't calibrated, so the
distance between the lines is **calibrated**:
- d = median(true speed × crossing time), on the dataset's own **train** clips (18) only;
- then tested on its **valid** clips (5).

Pass-by times from the annotations are not used. The test checks that calibration is
excluded from the test clips: corrupting a valid clip's true speed leaves `d` unchanged.

**Results.**

| | clips | MAE | RMSE | MAPE | max error |
|---|---|---|---|---|---|
| held-out "valid" clips | 5 | **1.24 km/h** | 1.52 km/h | **1.8 %** | 2.85 km/h (96 km/h car) |
| calibration clips (in-sample) | 18 | 0.84 km/h | 1.15 km/h | 1.5 % | — |

- All 23 clips were detected and timed, and every direction came out correct.
- The calibrated distance is 17.26 m. Across the 18 calibration clips it ranged from 16.93
  to 18.47 m, a coefficient of variation of 2.5 %. So one calibration fits speeds from 35
  to 101 km/h.
- Held-out clips: 41 → 39.9, 54 → 54.2, 65 → 66.3, 80 → 79.2, 96 → 98.9 km/h.
- Per clip: `outputs/metrics/vs13_validation_per_clip.csv`. Summary:
  `outputs/metrics/vs13_validation_summary.json`.

**Margin of error (leave-one-out over all 23 clips).** Each clip is predicted with a line
distance calibrated on the other 22 clips only:

| n | MAE | RMSE | MAPE | bias | max error | within ±2 km/h | within ±3 km/h | ≈95 % band |
|---|---|---|---|---|---|---|---|---|
| 23 | **1.00 km/h** | 1.30 km/h | **1.7 %** | −0.20 km/h | 2.85 km/h | 83 % | **100 %** | **±2.6 km/h** |

Slow cars have the largest relative error (35 / 38 km/h: −2.4 / −2.3 km/h, about −6 to
−7 %), because their crossing takes longer. Stored in `vs13_validation_summary.json` →
`leave_one_out_all_clips`. Demo clips for the presentation are built by
`python -m src.tools.make_demo_clips`. That run uses the held-out clip "80", where the AI
measured 79.18 km/h against a true 80.

**What this does and does not show.**
- **It shows** the detect → track → time chain measures real cars to within about 2 %
  once the line distance is right.
- **It does not show** accuracy with a *typed-in* distance. Here the distance was
  calibrated from known speeds; on a new road a measured distance is needed, and any error
  in it carries straight into the speed.
- **Limited conditions:** one car, one site, daylight, one vehicle per clip, constant
  speed, and only 5 test clips. No night, rain, traffic jams, occlusion or several
  vehicles at once.
- The dataset page says the camera was moved between some recordings. For this car the
  timings stayed consistent anyway, which suggests similar placement.
