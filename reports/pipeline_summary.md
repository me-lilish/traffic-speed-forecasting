# Pipeline run summary (auto-generated)

Generated: 2026-11-19 11:32:53  |  seed = 42

## Dataset A: Smart Mobility Traffic Dataset (Ziya, Kaggle)

- Source: Ziya (2025). Smart Mobility Traffic Dataset. Kaggle. https://www.kaggle.com/datasets/ziya07/smart-mobility-traffic-dataset
- Target: `Traffic_Speed_kmh` (unit: km/h)
- Features (17): `Vehicle_Count`, `Road_Occupancy_%`, `Accident_Report`, `Sentiment_Score`, `Ride_Sharing_Demand`, `Parking_Availability`, `Emission_Levels_g_km`, `Energy_Consumption_L_h`, `hour`, `day_of_week`, `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `Traffic_Light_State`, `Weather_Condition`
- Excluded: `Traffic_Speed_kmh` (target); `Traffic_Condition` (derived from speed/density/occupancy per dataset docs -> target leakage); `Latitude` (random points across a bounding box, not repeated sensor sites (see EDA)); `Longitude` (random points across a bounding box, not repeated sensor sites (see EDA))

### Chronological split

| split | rows | start | end |
|---|---|---|---|
| train | 3500 | 2024-03-01 00:00:00 | 2024-03-13 03:35:00 |
| validation | 750 | 2024-03-13 03:40:00 | 2024-03-15 18:05:00 |
| test | 750 | 2024-03-15 18:10:00 | 2024-03-18 08:35:00 |

### Validation comparison

| model | val MAE | val RMSE | val R² | TS-CV MAE (mean ± std) |
|---|---|---|---|---|
| Dummy (mean) | 18.571 | 21.468 | -0.002 | 18.756 ± 0.129 |
| Ridge | 18.594 | 21.552 | -0.010 | 18.901 ± 0.179 |
| RandomForest | 18.741 | 21.851 | -0.038 | 19.033 ± 0.176 |
| HistGradientBoosting | 19.014 | 22.326 | -0.084 | 19.709 ± 0.482 |

### Final test set (selected: **Dummy (mean)**, refit on train+val, evaluated once)

| model | MAE | RMSE | R² |
|---|---|---|---|
| Dummy (mean) | 18.798 | 21.643 | -0.000 |
| Dummy (mean) baseline | 18.798 | 21.643 | -0.000 |
| Same time last week (reference) (n=750) | 24.423 | 30.178 | -0.945 |

Test rows that exactly repeat a historical row at the same weekday/time: 0

Leakage demo (NOT used): adding `Traffic_Condition` gives validation MAE 15.621, R² 0.211.

Top permutation importances (test):

- `Vehicle_Count`: +0.000 MAE
- `Road_Occupancy_%`: +0.000 MAE
- `Accident_Report`: +0.000 MAE
- `Sentiment_Score`: +0.000 MAE
- `Ride_Sharing_Demand`: +0.000 MAE

## Dataset B: Traffic Speed Prediction (Sravan Satapathi, Kaggle)

- Source: Sravan Satapathi (2025). Traffic Speed Prediction. Kaggle. https://www.kaggle.com/datasets/sravansatapathi/traffic-speed-prediction
- Target: `Speed_Avg` (unit: unspecified (likely km/h or mph; not documented))
- Features (9): `Volume`, `hour`, `day_of_week`, `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `log_volume`
- Excluded: `Speed_Avg` (target); `Hour_Of_Day` (inconsistent with Timestamp (rounded hour); re-derived from Timestamp instead); `Day_Of_Week` (re-derived from Timestamp instead)

### Chronological split

| split | rows | start | end |
|---|---|---|---|
| train | 940 | 2024-05-01 00:30:00 | 2024-05-20 14:00:00 |
| validation | 202 | 2024-05-20 14:30:00 | 2024-05-24 19:00:00 |
| test | 202 | 2024-05-24 19:30:00 | 2024-05-29 00:00:00 |

### Validation comparison

| model | val MAE | val RMSE | val R² | TS-CV MAE (mean ± std) |
|---|---|---|---|---|
| RandomForest | 2.038 | 4.194 | 0.493 | 2.428 ± 0.424 |
| HistGradientBoosting | 2.125 | 4.002 | 0.539 | 2.578 ± 0.631 |
| Ridge | 3.166 | 4.903 | 0.307 | 3.722 ± 0.756 |
| Dummy (mean) | 3.745 | 5.964 | -0.025 | 4.196 ± 0.441 |

### Final test set (selected: **RandomForest**, refit on train+val, evaluated once)

| model | MAE | RMSE | R² |
|---|---|---|---|
| RandomForest | 1.745 | 2.996 | 0.887 |
| Dummy (mean) baseline | 4.506 | 8.932 | -0.005 |
| Same time last week (reference) (n=202) | 2.584 | 5.157 | 0.665 |
| RandomForest on non-repeated rows (n=132) | 1.885 | 3.237 | 0.789 |

Test rows that exactly repeat a historical row at the same weekday/time: 70

Top permutation importances (test):

- `Volume`: +1.758 MAE
- `log_volume`: +1.741 MAE
- `hour_cos`: +0.451 MAE
- `hour_sin`: +0.371 MAE
- `hour`: +0.196 MAE
