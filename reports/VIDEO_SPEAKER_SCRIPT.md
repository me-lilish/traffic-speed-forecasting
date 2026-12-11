# Speaker script — AI Video Speed Trap (8 slides, about 5 minutes)

Read the **Say** part out loud, look at **Point at** while you talk, and keep the
**Numbers** in your head. The **If a judge asks** answers are short on purpose: say them,
then stop. Every number comes from `reports/EXTERNAL_TESTS.md` and
`outputs/metrics/vs13_validation_summary.json`.

Timing: cover 30 s · how it works 40 s · maths 40 s · test 1 30 s · test 2 50 s ·
margin of error 50 s · scope 40 s · close 20 s (+ optional live demo 1–2 min).

---

## Slide 1 — "How fast is that car?"

**Say**
> "This car is driving at 80 kilometres per hour — a speed meter in the car says so. Our AI
> only watched the video, and it said 79. That's the idea: upload a road video, and the AI
> finds every vehicle, follows it, and measures how fast it's going. We tested it on 23 real
> drives: on average it was off by one kilometre per hour, and every single one was within
> three."

**Point at** the playing clip (the green box and its "79 km/h" label), then the three numbers.

**Numbers** true 80 → AI 79 km/h · ±1.0 km/h average error · 23 real drives · 100 % within ±3 km/h.

**If a judge asks**
- *"Why is the clip slow?"* — "It's shown at half speed so you can see the box and label."

---

## Slide 2 — "Three steps from video to speed"

**Say**
> "Three steps. One: upload a video from a camera that doesn't move — a phone on a tripod
> or a traffic camera. Two: draw two lines across the road and type the real distance
> between them in metres. Three: the AI — a pretrained detector called YOLOv8 — spots every
> car, bus, truck and motorbike, follows each one from frame to frame, and times it between
> the two lines."

**Point at** the little road on the right: the car drives from line A to line B, 17.3 m apart.

**Numbers** 2 lines · 1 distance · 4 vehicle types · runs on a normal laptop CPU.

**If a judge asks**
- *"Why do I need to type a distance?"* — "A camera sees pixels, not metres. The distance
  turns pixels into real speed, and it's what makes the result accurate."
- *"Does it need a GPU?"* — "No, it runs on a laptop CPU."

---

## Slide 3 — "Speed = distance ÷ time"

**Say**
> "The maths is simple, so anyone can check it. The lines are 17.26 metres apart. The car
> took 0.785 seconds to go from one line to the other. That's 22 metres per second, or 79.2
> kilometres per hour. The real speed was 80 — about one percent off. Three details make it
> precise: we follow where the car touches the road, not the middle of its box; we work out
> the exact crossing moment between video frames; and we use the real distance."

**Point at** the equation tiles as they pop in, ending on the orange 79.2 km/h.

**Numbers** 17.26 m ÷ 0.785 s = 22.0 m/s = 79.2 km/h · true 80 · video = 30 frames/s = 33 ms per frame.

**If a judge asks**
- *"How can timing be precise at 30 frames per second?"* — "We interpolate: if the car is
  just before the line in one frame and just past it in the next, we compute where in
  between it crossed."

---

## Slide 4 — Test 1: "A video where we know the exact answer"

**Say**
> "First we tested it where the answer is known exactly: a computer-made video with two
> buses moving at precisely 36 and 54 km/h, one going down, one going up. The AI said 36.1
> and 54.3 — under one percent off — and got both directions right. That proves the whole
> chain works. But it's synthetic, so the real test is next."

**Point at** the playing video, then the table.

**Numbers** 36.0 → 36.1 (+0.4 %) · 54.0 → 54.3 (+0.6 %) · both directions correct.

---

## Slide 5 — Test 2: "Real cars, real speed meter"

**Say**
> "This is the real test. A research team in Montenegro filmed one car driving past a
> roadside camera 23 times, at speeds from 35 to 101 km/h, with cruise control and a speed
> meter. Across is the true speed, up is what our AI measured. A perfect AI would put every
> dot on the dashed line — and they're all right next to it. On average it was off by one
> kilometre per hour, 1.7 percent. All 23 were within three km/h. And to be fair, each
> drive was measured with settings learned only from the other 22."

**Point at** the dots appearing along the dashed line, then the four number cards.

**Numbers** 1.0 km/h · 1.7 % · 100 % within ±3 km/h · 83 % within ±2 km/h · 23 drives, 35–101 km/h.

**If a judge asks**
- *"What dataset?"* — "VS13, a public research dataset (Djukanović et al., TELFOR 2022),
  with true speeds from a speed meter."
- *"Isn't 23 drives small?"* — "Yes, it's one car on one road. It shows the method is
  accurate; it doesn't yet prove every road and camera."
- *"What does 'learned from the other 22' mean?"* — "The road had no marked distance, so we
  learned the distance between the lines from other drives — never from the drive being
  tested."

---

## Slide 6 — Margin of error: "About ±2.6 km/h"

**Say**
> "How wrong can it be? Each bar is one real drive, slowest on the left, fastest on the
> right. Up means the AI said too fast, down means too slow. The typical error is about 1.3
> kilometres per hour, and about 95 percent of measurements should land within plus or
> minus 2.6 — that's our margin of error. The worst of the 23 was 2.85 too fast. Slow cars
> have a bigger percentage error, about 6 percent at 35 km/h. And the biggest factor of all
> is the distance you type in: if it's 5 percent wrong, every speed is 5 percent wrong."

**Point at** the shaded band (±2.6), the tallest bar (+2.85), the left-most bars (slow cars).

**Numbers** RMSE 1.3 km/h · 95 % band ±2.6 km/h · worst +2.85 km/h · bias −0.2 km/h ·
slow cars −6 to −7 %.

**If a judge asks**
- *"Is it biased?"* — "Barely: the average error is −0.2 km/h, so it doesn't systematically
  over- or under-estimate."
- *"Could you use it for speeding tickets?"* — "No. Enforcement needs certified devices and
  much more testing. It's a measurement and analysis tool."

---

## Slide 7 — "Where it's proven, and where it isn't yet"

**Say**
> "Being honest about scope: it's proven in daylight, with a fixed roadside camera, at 35 to
> 101 km/h, one vehicle at a time. Not tested yet: night and rain, heavy traffic where cars
> hide each other, other roads and cameras, and a distance you measure yourself on a new
> road. The golden rule: measure the distance between the lines carefully. And the detector
> is AGPL-licensed, which matters if this is ever sold."

**Point at** the two columns, then the golden-rule line.

**If a judge asks**
- *"What would you test next?"* — "Night and rain footage, several cars at once, and a road
  where we measure the line distance with a tape, then compare to a speed gun."

---

## Slide 8 — "Upload a video. Get every car's speed."

**Say**
> "To try it: start the dashboard, open the Video Speed page, upload a clip, draw two lines,
> enter the distance — or press the demo button to see it in seconds. You get a table of
> speeds, an annotated video and a spreadsheet. One kilometre per hour average error on real
> cars, and 95 percent within 2.6. Thank you!"

**Live demo (optional, 1–2 min)**: `.\.venv\Scripts\streamlit.exe run app.py` → **Video
Speed** → "Use synthetic demo video" → "Measure vehicle speeds" → show the table (36.1 and
54.3 km/h) and play the annotated video.

---

## Pocket answers

| Question | Answer |
|---|---|
| Which AI model? | YOLOv8n (Ultralytics), pretrained on the COCO image dataset, plus ByteTrack to follow each vehicle. |
| Did you train it? | No retraining: we use the pretrained detector; our work is the tracking-to-speed method and its testing. |
| How fast does it run? | About 10 minutes for 23 full-HD 10-second clips on a laptop CPU. |
| What if two cars cross together? | The tracker gives each car its own ID; multi-car accuracy isn't measured yet. |
| Could it work in Algeria? | The method is road-independent, but it needs a measured line distance on each new road and a local test. |
| Privacy? | It measures speed only; no faces or plates are read or stored. |
