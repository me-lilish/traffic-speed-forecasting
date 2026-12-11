# Speaker script — Traffic Speed Forecasting (10 slides, ~8 minutes + demo)

How to use this: read the **Say** block out loud (it is written to be spoken), glance at
**Point at** while you talk, and keep the **Numbers** in your head. The **If a judge asks**
answers are short on purpose — say them, then stop.

Timing guide: cover 30 s · slides 2–4 about 60 s each · results 75 s · struggles 60 s ·
product + live demo 2 min · video 60 s · trust 45 s · close 20 s.

Golden rules for Q&A: never round our results upward; when something is a limit, say
"that's a limit, here's how we'd fix it"; every number below is in `reports/`.

---

## Slide 1 — Cover: "Predicting freeway speed before it happens"

**Say**
> "Every traffic operator asks the same question: what will this road look like in half an
> hour? We built a system that answers it for 307 freeway sensors in California, from five
> minutes up to one hour ahead. And we added a second tool that measures the speed of each
> vehicle in a video. Everything you'll see was tested honestly on data the models never saw."

**Point at** the three numbers at the bottom: 307 sensors · 5–60 minutes · −27.5 %.
The animation on the right is decorative (traffic, one lane slowing, two measurement lines).

**Numbers** 307 sensors · forecasts 5, 15, 30, 60 min ahead · −27.5 % error at 60 min.

**If a judge asks**
- *"Is this live?"* — "No. It's a historical benchmark: we replay real past data and
  predict the part the model hasn't seen. Going live needs a live data feed."

---

## Slide 2 — The challenge

**Say**
> "The task is simple to state. Take the last hour of one sensor — twelve readings of speed,
> vehicle count and lane occupancy — and predict its speed 5, 15, 30 and 60 minutes later.
> The rule we never break: no information from the future is used as input. The data is the
> public PEMS04 benchmark from California's transport department: 307 sensors, 59 days, a
> reading every five minutes. We verified the files and checked which column really is speed
> by its values, not just its name."

**Point at** the four horizon chips (60 min is highlighted — the hardest one), then the
data card.

**Numbers** 12 readings = 1 hour · 307 sensors · 59 days · 16,992 readings per sensor ·
340 links between sensors.

**If a judge asks**
- *"Why speed and not flow?"* — "Speed is what drivers and operators feel: delays, travel
  time, congestion alerts. It was our fixed target from the start; we never switched it."
- *"Where does the data come from?"* — "Caltrans PeMS, packaged as a research benchmark on
  Hugging Face. We downloaded it with checksums verified."

---

## Slide 3 — The data, honestly: "It looked perfect. That was the warning."

**Say**
> "This is the slide most projects skip. The data had zero gaps in 5.2 million readings —
> real sensors always have gaps, so it had already been filled in by the agency. We found
> 82,935 speed readings while no car was passing, and 70 sensors frozen on the same value
> for an hour or more. There are no dates and no map either. We kept all of this and
> documented it, instead of quietly deleting it. The curve shows the real daily rhythm:
> average speed drops in two dips, very likely the rush hours."

**Point at** the four numbers left to right, then the curve's two dips.

**Numbers** 0 gaps · 82,935 speeds with zero cars · 70 frozen sensors (longest ≈ 25 h) ·
daily dips from 67 to 60 and 57 mph · a 7-day cycle confirmed.

**If a judge asks**
- *"Doesn't imputed data make your results look better?"* — "Partly, yes, and we say so:
  some 'true' speeds are estimates. We kept them because deleting them would be a hidden
  choice of its own."
- *"Why no dates?"* — "The files only have a step number. Papers say it's Jan–Feb 2018, but
  the files don't, so we never invented a calendar. Models only know the position in the
  daily and weekly cycle."

---

## Slide 4 — Method: "A test that can't cheat, five models to compare"

**Say**
> "The most common way traffic models look better than they are is by leaking the future
> into training. So we split the timeline first: the first 70 percent trains, the next 15
> tunes, and the last 15 percent — about nine days — is the exam, opened once. No forecast
> target ever crosses a boundary. We even have an automated test that overwrites all future
> values with noise and checks that the model's inputs don't change at all. Then we compare
> five models, from the simplest rule — 'the speed stays the same' — up to a neural network."

**Point at** the timeline bar (blue train, amber tune, white test), then the GRU card.

**Numbers** 70 / 15 / 15 split · 3.64 million training windows · test ≈ 9 days ·
5 models: persistence, moving average, Ridge, gradient boosting, GRU.

**If a judge asks**
- *"Why not shuffle the data randomly?"* — "Random splits let the model see minutes right
  before and after each test point — that's cheating for time series. Time order is the
  honest way."
- *"What is 'persistence'?"* — "The baseline that says nothing changes. It's surprisingly
  hard to beat at short horizons, which is why every result is compared to it."
- *"Why a GRU?"* — "It's a small recurrent network that reads the hour as a sequence. It
  trains on a normal laptop CPU in about 8 minutes."

---

## Slide 5 — Results: "The further ahead, the bigger the win"

**Say**
> "Here are the results on the nine days the models never saw. Grey is 'speed stays the
> same', blue is gradient boosting, orange is our neural network. At five minutes everyone
> is close — traffic rarely changes that fast. One hour ahead, the GRU makes 27.5 percent
> less error: 2.16 mph instead of 2.99. Important: we chose the GRU on the tuning period
> before opening the test, and it held up. In absolute terms that's under one mile per
> hour — useful, not magic."

**Point at** the 60-minute group of bars (biggest gap), then the big −27.5 %.

**Numbers** GRU average error: 0.94 / 1.43 / 1.80 / 2.16 mph at 5 / 15 / 30 / 60 min ·
vs persistence −9.6 / −13.6 / −18.3 / −27.5 % · boosting best R² 0.735 vs 0.419 ·
roughly 95–98 % accurate in percentage terms (error 1.7–5.0 % of speed).

**If a judge asks**
- *"What's the accuracy?"* — "It predicts a number, so we measure error: about 1 mph at
  5 minutes and about 2 mph at an hour, on speeds around 65 mph — roughly 2 to 5 percent."
- *"Is the difference significant?"* — "It's one nine-day test period with 779,000 cases
  per horizon, but we did not compute confidence intervals. That's on our list."
- *"Why did Ridge do so badly?"* — "It's linear; traffic breakdowns aren't. It's barely
  better than persistence, and we report that."

---

## Slide 6 — Where it struggles: "Strong in sudden change, weak in a lasting jam"

**Say**
> "Now the part we could have hidden. When a road is already jammed and stays jammed, the
> simple rule wins: the models have learned that traffic usually recovers, so they expect it
> too early. Where they shine is sudden change — they cut the error in half, from 22 to 11
> mph — but even there they're off by 11 to 13 mph. A real example: sensor 27 dropped from
> 66 to 22 mph within an hour. Persistence saw nothing, the GRU predicted 55, boosting 44.
> They saw part of it coming, none saw all of it."

**Point at** the highlighted orange row (congested — persistence wins), then the sensor 27
card.

**Numbers** congested at 60 min: persistence 3.68 vs GRU 6.09 mph · sudden change:
22.47 → 11.41 (boosting) · free-flow: 1.64 → 1.30 (GRU) · sensor 27: 66 → 22 mph.

**If a judge asks**
- *"Can you fix the jam weakness?"* — "Yes — train with more weight on congested cases, or
  switch to persistence when the road is already jammed. It's our first next step."
- *"How is 'sudden change' defined?"* — "Speed moving 10 mph or more within the horizon.
  It uses the outcome, so it's only for analysis, never for prediction."

---

## Slide 7 — Product: "A dashboard anyone can use" → LIVE DEMO

**Say**
> "All of this is in a dashboard. Five pages explore the data and results; two are
> hands-on. Let me show you."

**Demo (≈ 2 min)** — dashboard at `localhost:8501` (start with
`.\.venv\Scripts\streamlit.exe run app.py` before you present):
1. **Forecasting**: sensor 27, horizon 60 min, slider to t ≈ 16905 → history, all models,
   and the real collapse to 22 mph. "These are saved predictions, never re-trained on refresh."
2. **Your Own Data**: upload `samples/your_own_data/breakdown.csv`, set sensor **106**, day
   **2**, step **63** → actual drops 73 → 39 mph; GRU 48, boosting 43, persistence 73.
3. **Video Speed** (or do it on slide 8): "Use synthetic demo video" → "Measure vehicle
   speeds" → 36.1 and 54.3 km/h for buses that truly drive 36 and 54.

**Numbers** 7 pages · saved predictions equal a fresh model re-run exactly (difference 0.0).

**If a judge asks**
- *"Can I type my own numbers?"* — "Yes, that's the Your Own Data page: one hour of
  readings in, forecasts out."
- *"Does it retrain when I click?"* — "No, it only reads saved results — fast and reproducible."

---

## Slide 8 — Video speed: "A virtual speed trap for any road video"

**Say**
> "The second tool answers a different question: how fast is each vehicle in a video? You
> draw two lines on the road and enter the real distance between them. A pretrained
> detector tracks each vehicle, and speed is distance divided by time between the lines.
> We tested it on a research dataset with speeds from a real speed meter: on five clips it
> never saw, it was off by 1.2 km/h on average — about 2 percent. One honest catch: there,
> we calibrated the line distance from other clips. On a new road you must measure that
> distance, because any error in it goes straight into the speed."

**Point at** the frame (boxes labelled 36 and 54 km/h), the three steps, then the table.

**Numbers** synthetic: 36.1 / 54.3 km/h for 36 / 54 · real VS13: 5 held-out clips, average
error 1.2 km/h (1.8 %), worst 2.85 km/h · calibrated distance 17.3 m (±2.5 % across clips).

**If a judge asks**
- *"Does it work at night or in rain?"* — "Not tested. Our real test was one car, one road,
  daylight."
- *"Several cars at once?"* — "The tracker handles several vehicles; the real-footage test
  had one car per clip, so multi-car accuracy isn't measured yet."
- *"Which model detects cars?"* — "YOLOv8n from Ultralytics, pretrained, running on CPU.
  Note it's AGPL-licensed, which matters for commercial use."

---

## Slide 9 — Trust and scope: "Checked, re-run, and honest about limits"

**Say**
> "Why should you trust these numbers? 51 automated tests cover the risky parts, from
> leakage to the video maths. The dashboard's predictions match a fresh re-run of the
> models exactly, and two full rebuilds from scratch gave identical results. And here are
> the limits, in our own words: we also ran the models, unchanged, on a different
> California network — they did not beat the simple rule on average there. So before this
> is used anywhere new — including Algerian roads — it has to be retrained and re-validated
> on local data."

**Point at** 51/51, then the PEMS08 line in the Limits card.

**Numbers** 51/51 tests · 0.0 difference · 2 identical rebuilds · PEMS08 transfer at 60 min:
2.25 vs 2.23 mph (persistence slightly better), but sudden changes 13.5 vs 20.7 mph.

**If a judge asks**
- *"Would it work in Algeria?"* — "Not as is — we proved even another California network
  needs retraining. The pipeline is ready to retrain on local sensor data in about 18 minutes."
- *"What would you do with more time?"* — "Fix the congestion weakness, test over several
  periods, use the whole sensor network, and collect local data and video."

---

## Slide 10 — Close: "Three commands on any Windows laptop"

**Say**
> "Everything is reproducible with three commands: set up the environment, rebuild every
> result from the raw download in about 18 minutes on a normal CPU, and start the
> dashboard. Data from Caltrans PeMS, car detection by Ultralytics YOLOv8. Thank you —
> happy to take questions, and the dashboard is open if you want to try it."

**Numbers** 3 commands · ~18 min full rebuild on CPU.

---

## Extra answers to keep in your pocket

| Question | Short answer |
|---|---|
| How big is the test? | 779,166 forecasts per horizon over ~9 days (2,538 time points × 307 sensors). |
| Why compare to persistence? | It's the honest baseline; beating a weak baseline proves nothing. |
| Did you tune on the test set? | No. Settings were chosen on the validation period; the test period was evaluated after. A first full run is archived and gave the same conclusions. |
| What hardware? | A normal Windows laptop CPU (Ryzen 7, 16 GB RAM), no GPU. |
| What's R²? | Share of the variation explained; 1 is perfect. GRU 0.96 at 5 min, 0.70 at 60 min. |
| Biggest weakness? | Lasting jams, and it needs retraining for a new road network. |
| What would make it real-time? | A live feed of sensor readings every 5 minutes; the models already predict in milliseconds. |

Sources for every number: `reports/RESULTS.md`, `reports/EXTERNAL_TESTS.md`,
`reports/DATASET_ANALYSIS.md`, `outputs/metrics/`.
