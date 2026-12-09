# AmbuGreen ambulance vision model: design

Date: 2026-11-27. Status: draft, awaiting team approval. Reviewed once by an independent
reader. Their open points are answered below.

## Intent

AmbuGreen gives a green light to an ambulance at a two-lane intersection, shown on a
miniature maquette with toy vehicles. One camera per lane feeds a Raspberry Pi 4, which
decides per lane whether an ambulance is approaching and tells an Arduino Uno, which
drives six LEDs (red, yellow and green per lane).

This document covers the vision side: what each camera sees, what the model answers, how
it is trained, and how its answers become a priority request. The Uno light sequence is
summarised only where the vision side depends on it.

The numeric targets in the cahier des charges (model size, latency, recall) are **not
binding** for this design. Measured numbers are reported as they are.

## Goals

- Per lane, answer one question several times a second: is an ambulance approaching?
- Turn a confirmed "yes" into a priority request to the Uno, and end it once the
  ambulance is no longer seen.
- Run the model as int8 TFLite on the Pi 4.

## Non-goals

- Real streets. The system only ever sees the maquette (Claude's assumption, not
  contradicted by the team). Public real-world data is at most a warm-up.
- Locating vehicles (bounding boxes), counting them, or tracking them.
- Other emergency vehicles (fire, police) as their own class: they count as NORMAL.
- Running the model on the Uno.

## Anti-goals (failure even if it "works")

- A green given to a lane with no ambulance (false trigger), for example from a red or
  white toy car.
- A green that stays on after the ambulance has gone through.
- A dead Pi or camera leaving the lights stuck. The Uno must fall back to its normal cycle.

## Fixed hardware

Raspberry Pi 4, Arduino Uno, two cameras (school webcams if available, else two
smartphones streaming over the Pi's own Wi-Fi hotspot), six LEDs. Training happens on a
team laptop (an NVIDIA RTX 4050 is available). The design must work with either camera
kind. Frame reading sits behind one small interface so the choice can be made late.

## Schedule (from the cahier des charges)

S3 maquette and camera placement · S4 data collection, labelling, baseline, Uno sketch ·
S5 transfer learning, int8, float-vs-int8 tests · S6 integration, stream tests,
robustness · S7 defence. The whole team works on every part. There are no per-role
owners.

Everything is simulated before it is wired. The simulation has its own design document.

## Decisions made with the team

1. **Each camera sees only its approach.** It looks upstream along its lane and the frame
   ends at the stop line. A vehicle that has crossed the line leaves the view. So
   "ambulance visible" means "ambulance approaching", and "not visible" means none, or it
   has already passed. Camera placement must respect this. It is what makes a classifier
   enough. **Each camera also sees only its own lane** (confirmed by the team): the other
   lane's approach is out of frame, so an ambulance in the other lane never appears in
   this lane's images.
2. **Per-lane binary image classifier, AMBULANCE / NORMAL**, not an object detector.
3. **Approach A first:** the model sees the whole camera frame, resized to a larger input
   than the cahier's 96×96. **Fallback B** if A is not good enough: the model sees a fixed
   rectangle of the frame covering the approach zone (set once per camera in a config
   file), resized to about 160×160.
4. **The Uno owns the lights and the safety rules**, unchanged from the cahier: normal
   cycle; on a priority request, yellow 3 s for the other lane, all-red 1 s, then green for
   the ambulance lane; the Pi sends a heartbeat every 500 ms, and after 2 s without one the
   Uno returns to the normal cycle through yellow.

## Approaches considered

| | Model input | Trade-off | Status |
|---|---|---|---|
| A. Whole frame, larger input | Full camera view | Simplest, nothing to set per camera. A distant toy is a small part of the image | **Chosen first** |
| B. Fixed approach-zone crop | Rectangle chosen per camera | The ambulance fills more of the image, and the other lane cannot trigger this lane. The crop must be reset if a camera moves | **Fallback** |
| C. Object detector (small YOLO / SSD) | Boxes per vehicle | Gives positions, which decision 1 makes unnecessary. Box labelling costs more and it runs slower on the Pi | Rejected |

## Model

- **Backbone:** MobileNetV2 with ImageNet weights, global average pooling, a 2-class
  softmax head. Train the head with a frozen backbone, then fine-tune the top layers.
  Evidence: with no training, the stock ImageNet model at α = 0.35 and 96×96 ranked
  "ambulance" (class 407) in its top 5 for 93 % of 84 real ambulance crops, and for 3 %
  of 60 car crops.
- **Input size for A:** 224×224 (Claude's call). The Pi has plenty of headroom: the
  α = 0.35, 96×96 int8 model ran at 0.30 ms per image on the laptop CPU.
- **Width α:** left to the builder. Compare 0.35 and 1.0 at 224 on the maquette
  validation set, and keep the smaller one unless the larger one is clearly better.
- **Quantization:** full int8 post-training quantization, calibrated on about 300 real
  maquette frames (not random data). Check the int8 model against the float model on the
  same test set.

## Data

All images used to train and test the final model come from the maquette, from the final
cameras, at their final positions.

- **Own photos:** both classes from both cameras. NORMAL must include empty lanes,
  ordinary toy cars, and red and white toy cars. AMBULANCE must
  include several toy ambulances, at the far end of the view and close to the stop line,
  partly hidden.
- **Test set:** photos taken on a different day (different light), never used in
  training or validation.
- **Warm-up data (optional):** the Roboflow "Smart Traffic light" set (1,246 toy-vehicle
  images, CC BY 4.0), **after re-labelling it ourselves**. Its Ambulance label is
  unreliable: images tagged Ambulance were seen with no ambulance in them. Open Images
  ambulance crops are a second, real-world option.
- **Labelling:** one label per image. An image showing any part of an ambulance in this
  lane's view is AMBULANCE.
- **Hands:** if the toys are pushed by hand, hands appear in both classes, so the model
  cannot learn "hand = ambulance" (Claude's call).

## Decision logic on the Pi

Per lane, on every frame:

1. Run the model and get the ambulance score.
2. **Confirm** after N consecutive frames above the trigger threshold (N = 3 in the
   cahier).
3. **Release** once the score has stayed below a lower release threshold for 3 s. The
   Uno also caps a green at 30 s.
4. **Two lanes at once:** the first lane confirmed wins. The other waits until the
   first is released, or has held priority for 30 s. A lane given up after 30 s cannot request
   again until its score has dropped and it has been released.
5. **Cool-down:** after a release, a lane cannot request priority again for 10 s
   (cahier value).
6. A lane whose camera stream is lost never requests priority.

Thresholds are tuned on the validation set, then checked in a continuous stream test.

**Serial protocol (Claude's call):** every 500 ms the
Pi sends one line that is both the heartbeat and the state, carrying the model version
and the priority flag for each lane. The Uno starts the priority sequence when a lane's
flag goes up, and ends it (through yellow) when the flag goes down, after 30 s, or when
heartbeats stop for 2 s. So the Pi alone decides when an ambulance is gone, and the Uno
alone enforces safety.

**Frame rate:** 10 frames per second per lane, so confirming over 3 frames takes about
0.3 s. A toy pushed quickly through the view must stay visible for longer than that.
The stream test checks this.

## When to switch from A to B

Claude's proposal, for the team to confirm:

- On the maquette test set, at the chosen threshold, A catches fewer than 90 % of
  ambulance images, **or**
- A 10-minute stream test with ordinary toy traffic produces any false green.

If either happens, build B and run the same evaluation. Keep A's results for the report
so the two can be compared.

## Evaluation

- Per class: precision, recall, F1 and a confusion matrix, with AMBULANCE recall and
  false triggers reported first.
- Float vs int8 on the same test set.
- Inference time and memory on the Pi 4.
- The 10-minute stream test: count false greens, and measure the delay from an ambulance
  entering the view to the Uno receiving the command.
- Robustness checks: low light, backlight, a partly hidden ambulance, motion blur, a
  slightly moved camera, red and white cars.

## Left to the builder

- The α choice (above), training hyperparameters, augmentation.
- How frames are read from the cameras (USB or the phones' video streams) and the
  serial message format to the Uno.
- Project layout, settings file, tests.
