# Dataset analysis: PEMS04 (Hugging Face `Davidham3/pems-stsgcn`)

All numbers below were produced by `src/data/inspection.py` (output:
`outputs/metrics/dataset_summary.json`) and `run_pipeline.py --steps prepare`
(`data/processed/prep_meta.json`). Re-run with
`.\.venv\Scripts\python.exe -m src.data.inspection`.

## 1. Provenance, licence and attribution

| Item | Finding |
|---|---|
| Source repo | `Davidham3/pems-stsgcn` (Hugging Face dataset), retrieved 2026-11-19 with `huggingface_hub` and no token |
| Packaging | Parquet re-packaging of the STSGCN (AAAI 2020) release, github.com/Davidham3/STSGCN commit `3f825f6`. The dataset card says the files are bit-identical to the original `.npz`/`.csv` |
| Packaging licence | Apache-2.0 (dataset card metadata) |
| Underlying data | Caltrans Performance Measurement System (PeMS), California DOT |
| Files in repo (verified via API) | 12 files: PEMS03 (series, edges, sensors), PEMS04 (series, edges), PEMS07 (series, edges), PEMS08 (series, edges), README.md, metadata.json |
| Files downloaded | `PEMS04/PEMS04_series.parquet` (20,354,128 B), `PEMS04/PEMS04_edges.parquet` (5,877 B), `README.md`, `metadata.json` |
| Integrity | SHA-256 of both PEMS04 files equals the hashes in the repo's `metadata.json` |
| **`PEMS04_sensors.parquet`** | **Does not exist on the Hub.** The task brief expected it. Only PEMS03 has a sensors file. There is therefore no mapping from node index to an original PeMS station ID, and there are no coordinates. |

**PeMS data-use conditions.** I could not find an authoritative PeMS licence text
online. Caltrans' PeMS page says access requires a free account. The Caltrans
Commercial Wholesale Web Portal (cwwp2.dot.ca.gov), which lists PeMS, points to its own
"Conditions of Use". Caltrans data agreements typically provide data "as is".
How this project handles it:
- The raw files are kept unchanged in `data/raw/`, are git-ignored and are **not redistributed**.
- Caltrans PeMS (origin), the STSGCN authors (benchmark preparation) and the Hugging Face
  packager (Apache-2.0 packaging) are credited in the README and the dashboard.
- **Open action for the user:** before any public release of derived data, read the PeMS
  account terms and the CWWP2 Conditions of Use.

## 2. Schemas (from parquet metadata)

`PEMS04_series.parquet`: 16,992 rows in 1 row group.

| column | type | content |
|---|---|---|
| `timestep` | int32 | 0 ... 16991, verified consecutive. A **step index, not a date** |
| `flow` | list<double> | 307 values per row |
| `occupancy` | list<double> | 307 values per row |
| `speed` | list<double> | 307 values per row |

`PEMS04_edges.parquet`: 340 rows, columns `from_id` int32, `to_id` int32 and `cost` double.

## 3. Dimensions

| | documented | verified |
|---|---|---|
| time steps T | 16,992 | 16,992 |
| sensors N | 307 | 307 (every vector has length 307) |
| channels | flow, occupancy, speed | 3 named columns |
| interval | 5 min | consistent: speed autocorrelation peaks at lag 288 (= 24 h) and lag 2016 (= 7 days) |

T / 288 = 59.0, so the series covers 59 daily periods.

First record, sensors 0–4: speed 67.9, 68.4, 68.2, 66.3, 65.4; flow 62, 56, 90, 32, 19;
occupancy 0.0077, 0.0112, 0.0143, 0.0074, 0.0073.
Last record: speed 67.0, 68.7, 65.2, 67.0, 65.4; flow 74, 71, 64, 43, 10.

## 4. Which channel is speed? (not inferred from position)

Channels are read **by column name**. The project never relies on a positional index into
the original tensor; its own order is `(speed, flow, occupancy)`, so speed is index 0. The
names were cross-checked against the values:

| check | result | consistent with |
|---|---|---|
| `speed` median 65.6, p1 22.8, max 85.2, 1-decimal grid (100 %) | yes | freeway speed in **mph** |
| `occupancy` within [0, 1], median 0.044 | yes | occupancy as a **fraction** of time the detector is occupied |
| `flow` 100 % integer, median 180, max 919 | yes | **vehicle counts per 5 min** (summed over lanes) |
| corr(speed, occupancy) = −0.83 | strongly negative | speed falls as density rises |
| corr(flow, occupancy) = +0.61 | positive | uncongested branch of the fundamental diagram dominates |

The dataset card states the packaging order `flow, occupancy, speed` and that `flow`
equals `original_npz[..., 0]`. That agrees with the above, but the code does not depend
on it.

## 5. Missing, zero, invalid and outlier values

| | speed | flow | occupancy |
|---|---|---|---|
| NaN | 0 | 0 | 0 |
| zeros | **0** | 82,935 (1.59 %) | 83,044 (1.59 %) |
| negative | 0 | 0 | 0 |
| min / max | 3.0 / 85.2 | 0 / 919 | 0 / 0.7716 |
| 3×IQR outliers | 232,783 (4.5 %, almost all low-speed congestion) | 0 | 102,242 |

- **Zero speed is not treated as missing** (none occurs anyway). The cleaning rule marks
  speed invalid only outside [0, 100] mph, flow < 0, occupancy outside [0, 1], or NaN.
  **No value in PEMS04 violates these rules**, so nothing was imputed by this project and
  no target was excluded (`prep_meta.json` → `cleaning`).
- Low speeds (p1 = 22.8 mph; 5.3 % of values < 50 mph; 0.10 % < 10 mph) are real
  congestion events visible as synchronized dips across sensors. They are kept and are
  the hardest cases.
- "Outliers" by IQR mostly mark congestion, not errors, so they are **not removed**.

## 6. Has the data already been imputed? Evidence says yes (data-quality quirks)

1. **No gaps at all**: 0 NaN over 5.2 M values per channel. Raw loop-detector data always
   has gaps, so this is PeMS's own processed/imputed product.
2. **Speed reported without traffic**: 82,935 readings have flow = 0 (82,914 of them also
   have occupancy = 0), across 169 sensors. At those points speed is never 0 or missing
   (mean 68.0 mph, sd 2.5). A speed cannot be measured when no vehicle passes, so these
   values are almost certainly imputed or default free-flow speeds.
3. **Frozen values**: 70 sensors have runs of ≥ 12 identical consecutive speeds (49,915
   values in such runs). The longest run is 306 steps (≈ 25.5 h). 86,426 cases (1.66 % of
   step transitions) leave all three channels unchanged. This is typical of imputed or
   stuck detectors.
4. Speed is quantized to 0.1 mph (100 % of values).

**Consequence:** some "ground truth" speeds are themselves imputed. Errors measured on
them partly measure agreement with PeMS's imputation, not with real traffic. These points
are **kept** in training and evaluation; the files do not reliably flag them, and
dropping them would introduce another, undocumented selection. This limitation is stated
in the technical report and the README.

## 7. Temporal structure

- There is no date/time column. `timestep` is a consecutive integer index, and **no
  calendar dates are invented anywhere** in this project. (The literature often says
  PEMS04 covers Jan–Feb 2018, but these files do not record it, so it is not used.)
- Strong periodicity: speed autocorrelation 0.72 at lag 288 and 0.77 at lag 2016, with a
  negative value at lag 144. This supports a contiguous 5-min series with daily and
  weekly cycles.
- `daily_phase_profile.png` (phase = t mod 288): two pronounced speed dips, around phase
  70–110 and phase 180–225. If phase 0 were midnight these would be the AM and PM peaks,
  but the clock alignment is **not documented**, so the axis is labelled as a phase.
- Mean speed per 288-step block shows a repeating pattern of 2 high-speed blocks every 7
  blocks (blocks 5–6, 12–13, 19–20, 26–27, ...): a weekly cycle (likely weekends;
  weekday names are not asserted).
- Models use only **phase features** (sin/cos of t mod 288 and t mod 2016). These depend
  on the verified 5-min spacing and contiguity, not on any calendar assumption.

## 8. Graph (edges)

| | value |
|---|---|
| edges | 340, no self-loops, no duplicates |
| node ids | 0 ... 306, all within the sensor axis; every sensor appears in ≥ 1 edge |
| reverse pairs | **0**. Every edge appears in one direction only |
| connected components (undirected) | 12 (sizes 237, 32, 9, 9, 4, 3, 3, 2, 2, 2, 2, 2) |
| degree | mean 2.21, max 7 (in-degree max 5, out-degree max 3) |
| independent cycles | 45 |
| `cost` | min 3.2, median 367.2, mean 410.3, max 2712.1. **Metres** per the dataset card |

Validation before using the graph (spatial experiment):
- **Direction:** with no reverse edges, `from_id → to_id` *could* encode traffic
  direction, but no source documents this and the original sensor IDs are missing. The
  graph is therefore **treated as undirected** (neighbours on both sides of a sensor).
- **Distance units:** stated as metres on the card but **not independently verifiable**
  (median spacing 367 m is plausible for urban freeway detectors). The spatial feature
  uses a Gaussian kernel exp(−(d/σ)²) with σ = std(cost), which is **unit-invariant**.
- **ID mapping:** the card says node ids index the series' sensor axis. I tested this
  empirically on **training steps only**: the median correlation between standardized
  speed series of connected sensors is **0.50**, versus **0.33** for random sensor
  pairs. That is consistent with the documented mapping, so the spatial feature was
  enabled (`prep_meta.json` → `graph_validation`).

There are no coordinates, so the "Network View" uses a force-directed layout explicitly
labelled as non-geographic. No map is drawn.

## 9. Figures (`outputs/figures/`)

| file | content |
|---|---|
| `channel_distributions.png` | histograms of speed, flow and occupancy (log count) |
| `speed_over_time.png` | 4 random sensors + network mean over all 16,992 steps, with val/test boundaries |
| `speed_first_week.png` | first 2016 steps (7 × 288) |
| `sensor_comparison.png` | speed box plots for a subset of sensors, sorted by mean |
| `channel_correlation.png` | correlation matrix, speed–occupancy and flow–occupancy scatter |
| `daily_phase_profile.png` | mean speed by daily phase and by 288-step block (no clock or calendar labels) |
| `speed_autocorrelation.png` | autocorrelation up to lag 2100 |
| `network_graph.png` | sensor graph, force-directed (not geographic) |

## 10. Is the data suitable for the task?

Yes. A complete speed channel is present, clearly identified by name and value checks.
The 5-min order is verified by periodicity, and 16,992 steps allow a chronological
70/15/15 split with 2,549 test steps (≈ 8.9 daily periods). The **target stays future
speed**. Caveats: some targets are imputed (§6), no calendar is available, and sensor
metadata is missing.
