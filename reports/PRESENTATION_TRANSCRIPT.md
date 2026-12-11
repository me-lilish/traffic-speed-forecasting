# Presentation transcript — AI Video Speed Trap

Read this out loud while you click through the 8 slides. Text in **[brackets]** is what to
*do*, not say. About 5 minutes. Short, simple sentences on purpose — you can say them in
your own words.

---

### Slide 1 — "How fast is that car?"
**[Let the video play for 2–3 seconds before speaking.]**

"Look at this car. A speed meter inside it says it's driving at 80 kilometres per hour.

Our program only watched the video — no radar, no sensor — and it said 79.

That's our project: you give it a road video, it finds every car, follows it, and tells you
how fast it was going.

We tested it on 23 real drives. On average it was off by just 1 kilometre per hour, and
every single drive was within 3."

---

### Slide 2 — "Three steps from video to speed"
"Using it takes three steps.

One: upload a video from a camera that stays still — a phone on a tripod, or a traffic
camera.

Two: draw two lines across the road, and type the real distance between them, in metres.

Three: the AI does the rest. It uses a ready-made detector called YOLO that can spot cars,
buses, trucks and motorbikes in each picture. Then it follows each vehicle from frame to
frame, and times how long it takes to go from the first line to the second.

**[Point at the little animated car.]** It's basically an old-fashioned speed trap — two
marks and a stopwatch — but done by software."

---

### Slide 3 — "Speed = distance ÷ time"
"The maths is something everyone learned in school. Speed equals distance divided by time.

Here, the lines are 17.26 metres apart. The car needed 0.785 seconds to get from one line to
the other. That's 22 metres per second, which is 79.2 kilometres per hour. The real speed
was 80.

Three small tricks make it accurate. **[Point at each box.]**
We follow the point where the car touches the road, because the lines are drawn on the road.
Video has 30 pictures a second, so we estimate the exact crossing moment *between* pictures.
And we use the real distance — that's the most important input."

---

### Slide 4 — "A video where we know the exact answer"
"Before trusting it on real roads, we tested it on a video where we know the exact answer.

We made this video ourselves: two buses moving at exactly 36 and 54 kilometres per hour, one
going down and one going up.

The program said 36.1 and 54.3 — less than one percent off — and it got both directions
right.

This proves all the pieces work together. But it's a computer-made video, so the real test is
next."

---

### Slide 5 — "Real cars, real speed meter"
"For the real test we used a public research dataset from a university in Montenegro. They
filmed one car passing a roadside camera 23 times, at speeds from 35 to 101 kilometres per
hour, and recorded the true speed every time.

**[Point at the chart.]** Left to right is the true speed. Bottom to top is what our program
measured. If it were perfect, every dot would sit exactly on the dashed line. And they all
sit right next to it.

On average it was off by 1 kilometre per hour — 1.7 percent. All 23 drives were within 3.

To be fair, each drive was measured using settings learned only from the *other* 22 drives
— never from the drive being tested. So the program never saw the answer in advance."

---

### Slide 6 — "How wrong can it be?"
"So how wrong can it be? **[Point at the bars.]** Each bar is one real drive, slowest on the
left, fastest on the right. Up means the program said too fast, down means too slow.

Most errors are tiny. About 95 out of 100 measurements should land within plus or minus
2.6 kilometres per hour — that's our margin of error. The biggest miss of the 23 was 2.85.

Slow cars have a slightly bigger percentage error, because they take longer between the
lines.

And the most important thing for anyone using it: measure the distance between the lines
carefully. If that distance is 5 percent wrong, every speed is 5 percent wrong."

---

### Slide 7 — "Where it's proven, and where it isn't yet"
"We want to be honest about what we've proven.

It works in daylight, with a still camera, from 35 to 101 kilometres per hour, one car at a
time.

We have *not* tested it yet at night, in rain, or in heavy traffic where cars hide behind
each other. Those are our next steps.

And one practical note: the detector we use has an open-source licence that matters if
someone ever wants to sell this."

---

### Slide 8 — "Upload a video. Get every car's speed."
"You can try it yourself: open our dashboard, upload a video, draw two lines, type the
distance, and press the button. You get every car's speed, a video with the boxes drawn on
it, and a spreadsheet.

To sum up: about 1 kilometre per hour average error on real cars, and 95 percent of
measurements within 2.6.

Thank you — we're happy to answer questions, and we can show it live."

**[If there's time: open the dashboard → "Use a demo video" → "Measure speeds".]**

---

## If they ask… (short answers)

- **"Did you train the AI?"** — "No. We use a ready-made detector called YOLOv8. Our work is
  everything around it: following each car, the speed calculation, and testing it properly."
- **"What is YOLO?"** — "A well-known free AI model that finds objects in pictures and draws
  boxes around them."
- **"How do you know it's not just lucky on your data?"** — "We never tested a drive with
  settings learned from that same drive, and we also checked it on a different car it had
  never seen."
- **"Can it give speeding tickets?"** — "No. Tickets need certified, approved devices. This is
  for studying traffic."
- **"Does it work at night?"** — "We haven't tested that yet — it's on our list."
- **"Why do I need to type a distance?"** — "The camera only sees pixels. The distance turns
  pixels into real metres."
- **"How long does it take?"** — "A 10-second full-HD clip takes about half a minute on a
  normal laptop."
