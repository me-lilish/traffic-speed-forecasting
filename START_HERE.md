# START HERE — what this project is, in plain words

You don't need to know anything about AI to read this. If you can read Python and know what
a function and a loop are, you're fine.

---

## 1. The one-sentence version

**You give the app a video of a road. It finds every car, follows it, and tells you how fast
it was going — and we measured how often it's right.**

That's the part you present. (The project also contains an older part that *predicts future
traffic speed from sensor numbers*; it's explained briefly in section 9, but your
presentation doesn't use it.)

---

## 2. Why build this? (the "why" for the judges)

- Measuring vehicle speed normally needs **radar guns, laser devices or sensors buried in
  the road**. They're expensive and you need one per spot.
- **Cameras are everywhere** and cheap: phones, traffic cameras, CCTV.
- So the question is: *can a normal camera plus some software measure speed accurately
  enough to be useful* — for traffic studies, finding dangerous roads near schools, or
  checking whether traffic-calming measures work?
- It fits the hackathon theme of **smart mobility**: better information about traffic from
  cheap equipment.

What it is **not**: a speed-ticket machine. Enforcement needs certified, legally approved
devices. This is a measurement and analysis tool.

---

## 3. The idea is a speed trap you draw yourself

Old-school police speed traps worked like this: two marks on the road a known distance
apart, a stopwatch, and *speed = distance ÷ time*.

We do exactly the same thing, but with a video:

```
        line A  ─────────────────────   ← car crosses here at time t1
                       🚗
                       │  real distance on the road = d metres
                       ▼
        line B  ─────────────────────   ← car crosses here at time t2

        speed = d ÷ (t2 − t1)
```

1. You **draw two lines** across the road on the video (line A and line B).
2. You **type the real distance** between them in metres (measured on the real road).
3. The software **finds the moment each car crosses each line** and divides.

Example from the presentation (a real test car):
`17.26 m ÷ 0.785 s = 22.0 m/s = 79.2 km/h` — the car's speed meter said **80 km/h**.

(To go from metres per second to km/h, multiply by 3.6.)

---

## 4. Where's the "AI"? Only in one step: finding the cars

A computer doesn't "see" cars; a video is just a grid of coloured pixels, 30 times a second.
The hard part is answering **"where are the cars in this picture?"** That's what the AI does.

### 4a. The detector: YOLOv8 (the only AI model in this part)

- **YOLO** ("You Only Look Once") is a famous, free **object detector**. You give it one
  image; it gives back a list of boxes: *"car at these pixel coordinates, 92 % sure"*.
- It's a **neural network**: a very large math function with millions of numbers inside
  (called *weights*). Those numbers were set by its creators by showing it about **118,000
  labelled photos** (the COCO dataset's training set) — that process is called **training**.
- **We did not train it.** We downloaded the already-trained version (`yolov8n.pt`, 6.5 MB,
  "n" = nano, the smallest and fastest) and use it as-is. Think of it like importing a
  library: we call it, it returns boxes.
- We only keep 4 of its 80 object types: **car, motorcycle, bus, truck**.

Code: `model.track(frame)` in `src/vision/vehicle_speed.py`.

### 4b. The tracker: ByteTrack (not really AI, just clever matching)

The detector looks at each frame **separately**. It doesn't know that the car in frame 10 is
the same car as in frame 11. The **tracker** connects the dots: if a box in the next frame
is in almost the same place, it's probably the same car, so it gets the same **ID number**
(#1, #2, …). Now each car has a path through the video.

### 4c. Everything after that is normal programming

For each car's path, we check: in which frame did it cross line A, and in which frame line
B? That's just comparing numbers — no AI.

---

## 5. Three small details that make it accurate

1. **Which point of the car?** A box has many points. We use the **bottom-middle of the box**
   — where the wheels touch the road — because the lines are drawn *on the road*. The top of
   a tall truck would be in the wrong place.
2. **Between frames.** Video is 30 pictures per second, so one picture every 33 milliseconds.
   A car might be just before the line in one frame and just past it in the next. We
   **interpolate** (draw a straight line between the two positions) to estimate the exact
   moment it crossed, even between frames. That's like reading a value *between* two
   points on a graph.
3. **The distance.** The camera only knows pixels. Because of perspective, a pixel near the
   bottom of the image covers less road than a pixel near the top. That's why you must give
   the **real distance in metres** between the two lines. **This is the single most important
   input**: if the distance is 5 % wrong, every speed is 5 % wrong.

---

## 6. How do we know it works? (testing — the most important slides)

You can't just say "it works". You test it against the **true answer**, which is called the
**ground truth**.

### Test 1 — a fake video where we know the exact answer

We made a video ourselves: a bus picture moving across a grey road at exactly 6 pixels per
frame (and another at 9). With the lines 20 m apart, the true speeds are exactly **36.0 and
54.0 km/h**. The app said **36.1 and 54.3**. This is like a **unit test**: it proves all the
code pieces work together. But it's not a real road.

### Test 2 — real cars with a real speed meter (VS13 dataset)

A research team in Montenegro filmed **one car driving past a roadside camera 23 times**, at
speeds from 35 to 101 km/h, with cruise control on and the true speed recorded. They
published it for researchers (the "VS13" dataset). Perfect for us: real video + the right
answer.

One problem: the road had **no measured distance** between our two lines. So we **learned**
the distance from the drives themselves: `distance = true speed × time between lines`. That
came out to about 17.3 m, and it was almost the same for every drive (good sign).

**The fairness rule:** you may **never** learn the distance from the same drive you're
testing — that would be cheating, like seeing the exam answers. So we used
**leave-one-out**: to test drive #1, learn the distance from the other 22 drives; to test
drive #2, learn it from the other 22; and so on, 23 times.

### Results, explained

| Measure | Value | Plain meaning |
|---|---|---|
| Average error (MAE) | **1.0 km/h** | On average the app was 1 km/h away from the truth. |
| Average error in % | **1.7 %** | At 60 km/h that's about 1 km/h. |
| Within ±2 km/h | **83 %** | 19 of 23 drives. |
| Within ±3 km/h | **100 %** | All 23 drives. |
| Worst miss | **+2.85 km/h** | The largest mistake (a 96 km/h drive read as 98.9). |
| 95 % band | **±2.6 km/h** | About 95 out of 100 measurements should be this close. This is the **margin of error**. |
| Bias | **−0.2 km/h** | It doesn't systematically over- or under-read. |

RMSE (1.3 km/h) is another average that punishes big mistakes more; you can call it the
"typical error".

**Slow cars** had the biggest *percentage* error (about 6 % at 35 km/h). A slow car takes
longer between the lines, so small wobbles in the box position add up.

---

## 7. Overfitting and underfitting, in plain words (judges love this)

- **Overfitting** = memorising the exam instead of learning the subject. A method that's
  been tweaked until it's perfect on the test data, but fails on new data.
- **Underfitting** = too simple to work even on the data you have.

How we avoided **overfitting**:
- We **didn't train** the detector on these videos at all.
- The line positions and settings were **fixed before looking at any results**.
- The only number learned from data (the distance) was always learned **without the drive
  being tested** (leave-one-out).
- We tested again on a **completely different car** from the same dataset (see
  `reports/EXTERNAL_TESTS.md` and the dashboard section below) — data we never touched while
  building.

Why it's not **underfitting**: the error is about 1 km/h — small compared to normal speed
differences on a road. A method that was too simple would show large, systematic errors.

---

## 8. What it can't do yet (say this before a judge asks)

- Only tested in **daylight**, with a camera that **doesn't move**.
- Tested with **one car at a time** on real footage. Several cars at once works in the
  software, but its accuracy isn't measured with ground truth yet.
- **Night, rain, heavy traffic** (cars hiding each other): not tested.
- You must **measure the distance** between the lines on a new road.
- The YOLOv8 detector's licence (**AGPL-3.0**) matters if anyone ever sells this.

---

## 9. The other part of the project (only if a judge asks)

The project started as **traffic forecasting**: given the last hour of numbers from a road
sensor (speed, number of cars, how busy the lane is), predict the speed in 5–60 minutes.
We used real California data (PEMS04: 307 sensors, 59 days) and a few prediction models,
from the simplest ("speed stays the same") to a small neural network called a GRU. Best
result: about **2.2 mph average error one hour ahead, 27.5 % better than "speed stays the
same"** — but weak in long traffic jams and it didn't transfer to a different road network
without retraining. Details: `reports/RESULTS.md`. It's a separate tool from the video one.

---

## 10. How the code is organised (for a CS student)

```
speed_app.py                 ← the NEW video-only dashboard (Streamlit web app)
Start Speed Trap.bat         ← double-click this to open it
src/vision/vehicle_speed.py  ← the core: detect → track → crossing times → speed
src/vision/synthetic.py      ← makes the fake test video with known speeds
src/tools/vs13_validation.py ← the real-car test (leave-one-out etc.)
tests/                       ← 51+ automated tests (pytest)
models/vision/yolov8n.pt     ← the pretrained detector (downloaded, not trained by us)
reports/                     ← all write-ups; PRESENTATION_TRANSCRIPT.md is your script
```

The core loop, simplified:

```python
for frame in video:
    boxes = yolo.track(frame)                  # AI: where are the vehicles? (+ IDs)
    for box in boxes:
        tracks[box.id].append((frame_number, bottom_middle(box)))

for car_id, path in tracks.items():
    fA = crossing_frame(path, line_A)          # interpolated, can be "frame 135.4"
    fB = crossing_frame(path, line_B)
    seconds = abs(fB - fA) / fps
    speed_kmh = distance_m / seconds * 3.6
```

Tools used: **Python**, **OpenCV** (reading video), **Ultralytics YOLOv8** (detector +
ByteTrack), **Streamlit** (web dashboard), **pytest** (tests).

---

## 11. Words you might hear

| Word | Meaning |
|---|---|
| Model | A trained function that turns input (an image) into output (boxes). |
| Neural network | A kind of model made of layers of simple math with millions of tuned numbers. |
| Training | Setting a model's numbers by showing it many labelled examples. We didn't train YOLO. |
| Pretrained | Already trained by someone else; ready to use. |
| Inference | Using a trained model to get answers (what our app does). |
| Object detection | Finding objects in an image and drawing boxes around them. |
| Tracking | Following the same object across video frames with an ID. |
| Ground truth | The real, correct answer (here: the speed meter). |
| MAE | Mean absolute error: average size of the mistakes. |
| Margin of error | The range most answers fall within (here ±2.6 km/h for 95 %). |
| Overfitting | Looking perfect on known data, failing on new data. |
| Leave-one-out | Test each item using knowledge from all the *other* items only. |
| Interpolation | Estimating a value between two known points. |
| fps | Frames per second (videos here: 30). |
