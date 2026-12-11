# Sample inputs for the 'Your Own Data' page

Real 1-hour windows from the held-out test period (not used in training).
Chosen by rule: within each scenario, the window whose 60-min change is closest to
the scenario median. Upload a CSV, then set the sensor, day and step shown below.
Speeds in mph; predictions are what the saved models output for these inputs.

## free_flow.csv
- Scenario: speed >= 60 at t and |change in 60 min| < 2 mph (473,299 matching test windows)
- Enter: sensor **7**, day **1**, step **42**
- Speed now: 69.3 mph

| | +5 min | +15 min | +30 min | +60 min |
|---|---|---|---|---|
| **Actual** | 68.9 | 69.1 | 68.4 | 69.3 |
| persistence | 69.3 | 69.3 | 69.3 | 69.3 |
| moving_average | 68.8 | 68.8 | 68.8 | 68.8 |
| hgb_nospatial | 69.0 | 68.8 | 69.1 | 69.1 |
| gru | 69.1 | 69.1 | 69.2 | 69.2 |

## slowdown.csv
- Scenario: speed >= 55 at t, drops 10-25 mph within 60 min (12,361 matching test windows)
- Enter: sensor **62**, day **1**, step **68**
- Speed now: 72.6 mph

| | +5 min | +15 min | +30 min | +60 min |
|---|---|---|---|---|
| **Actual** | 71.6 | 71.3 | 63.4 | 57.7 |
| persistence | 72.6 | 72.6 | 72.6 | 72.6 |
| moving_average | 69.7 | 69.7 | 69.7 | 69.7 |
| hgb_nospatial | 71.6 | 70.7 | 67.8 | 64.1 |
| gru | 71.8 | 70.8 | 69.5 | 67.0 |

## breakdown.csv
- Scenario: speed >= 55 at t, drops more than 25 mph within 60 min (7,072 matching test windows)
- Enter: sensor **106**, day **2**, step **63**
- Speed now: 73.2 mph

| | +5 min | +15 min | +30 min | +60 min |
|---|---|---|---|---|
| **Actual** | 71.2 | 68.9 | 63.6 | 38.9 |
| persistence | 73.2 | 73.2 | 73.2 | 73.2 |
| moving_average | 71.5 | 71.5 | 71.5 | 71.5 |
| hgb_nospatial | 72.1 | 70.7 | 61.0 | 43.4 |
| gru | 72.5 | 70.5 | 64.9 | 48.3 |

## recovery.csv
- Scenario: speed < 40 at t, recovers by more than 15 mph within 60 min (11,506 matching test windows)
- Enter: sensor **83**, day **1**, step **76**
- Speed now: 36.7 mph

| | +5 min | +15 min | +30 min | +60 min |
|---|---|---|---|---|
| **Actual** | 33.6 | 38.6 | 61.3 | 66.6 |
| persistence | 36.7 | 36.7 | 36.7 | 36.7 |
| moving_average | 58.7 | 58.7 | 58.7 | 58.7 |
| hgb_nospatial | 34.4 | 36.2 | 34.2 | 53.6 |
| gru | 34.2 | 34.2 | 40.2 | 56.3 |

## lasting_jam.csv
- Scenario: speed < 40 at t and |change in 60 min| < 5 mph (10,445 matching test windows)
- Enter: sensor **300**, day **1**, step **86**
- Speed now: 24.2 mph

| | +5 min | +15 min | +30 min | +60 min |
|---|---|---|---|---|
| **Actual** | 21.9 | 21.4 | 22.0 | 24.1 |
| persistence | 24.2 | 24.2 | 24.2 | 24.2 |
| moving_average | 30.4 | 30.4 | 30.4 | 30.4 |
| hgb_nospatial | 23.5 | 20.9 | 20.6 | 26.3 |
| gru | 24.0 | 23.4 | 23.7 | 30.2 |
