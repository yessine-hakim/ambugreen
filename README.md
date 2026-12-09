# ambugreen

AmbuGreen : feu vert prioritaire pour les ambulances par TinyML (Raspberry Pi 4 + Arduino Uno)

A camera on each lane of a 2-lane crossing feeds a tiny ambulance classifier on a Raspberry Pi 4.
When an ambulance is confirmed, the Pi tells an Arduino Uno to give its lane a green light.

## Contents

- [How it works](#how-it-works)
- [Model](#model)
- [Getting started](#getting-started)
- [Simulation demo](#simulation-demo)
- [Arduino Uno](#arduino-uno)
- [Raspberry Pi 4](#raspberry-pi-4)
- [Repository layout](#repository-layout)

## How it works

1. **Camera:** one frame per lane, as RGB pixels.
2. **Model (Pi):** the int8 MobileNetV2 scores how likely the frame is to show an ambulance.
3. **Decision (Pi):** a lane is confirmed after 3 frames in a row at 0.5 or above. It is released
   once the score stays under 0.3 for 3 s, followed by a 10 s cool-down. A lane that holds priority
   for 30 s is given up until it is released, so a stuck camera cannot block the other lane.
4. **Serial line (Pi → Uno):** `HB v=<model version> p=<A|B|->` names the lane with priority, or none.
5. **Lights (Uno):** a state machine clears the other lane (yellow, then all red), gives the priority
   lane green, and returns to the normal cycle through yellow and all red.

Every threshold and timing lives in `config/ambugreen.yaml`.

## Model

MobileNetV2 (width 0.35, 224 x 224 input, ImageNet weights) with a 2-class head: ambulance / normal.
The head is trained for 10 epochs, then the top 20 layers are fine-tuned for 5 epochs. Pixel scaling
is inside the graph, so the model takes raw RGB pixels. It is exported as a full-int8 TFLite model
(`models/ambulance_mobilenetv2_int8.tflite`, 629 KB, built-in int8 ops only) for the Raspberry Pi 4.

### Results

Test split: 138 maquette photos the model never trained on (39 ambulance, 99 normal), split
70 / 15 / 15, stratified and grouped by photo so near-duplicates never cross splits.

| Model | Accuracy | Ambulance precision | Ambulance recall | Normal recall |
|---|---|---|---|---|
| Float (Keras) | 95.7% | 0.902 | 0.949 (37/39) | 0.960 |
| **Int8 (deployed)** | **97.8%** | **1.000** | **0.923 (36/39)** | **1.000 (99/99)** |

- The int8 model gives no false alarms: no normal car is scored as an ambulance.
- Int8 and float agree on 96.4% of test photos; int8 scoring higher is within noise (about 3 photos).
- 2.4 ms per image on a PC CPU with one thread; not yet timed on the Pi.
- A missed frame does not mean a missed ambulance: the Pi confirms over 3 frames in a row.
- Headless simulation: 116 of 120 ambulances given priority in an hour, 0 false greens. The mean wait
  for green is 4.3 s, counted from when the ambulance enters the camera's view, not from when it stops.
  It is close to the maximum because most ambulances in this run arrive while the other lane is green.

### Limits

- 39 ambulance test photos is small: one photo moves recall by about 2.5 points.
- Every photo comes from the maquette, so real cameras and lighting may score differently.
- One test photo labelled normal shows a toy ambulance.

## Getting started

Needs [uv](https://docs.astral.sh/uv/). Run everything from this folder.

```powershell
uv sync
uv run pytest -q
```

Retrain, export and evaluate the model (writes `models/` and the notebook's outputs):

```powershell
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/ambugreen_mobilenet_simulation.ipynb
```

## Simulation demo

```powershell
uv run python -m ambugreen.simulation
uv run python -m ambugreen.simulation --scenario 3
```

A 2-lane crossing driven by the real Pi decision logic and Uno state machine. Each lane camera shows
a photo from the notebook's test split (photos the model never trained on), scored live by the
committed int8 model. The side panel lists the scenario keys; `H` shows them all.

| Key | Action |
|---|---|
| `A` / `B` | send an ambulance down lane A / B |
| `1`–`4` | start a scenario: quiet road, rush hour, ambulance on the red lane, back to back |
| `SPACE` | pause |
| `N` | step one tick while paused |
| `+` / `-` | speed x0.5, x1, x2, x4 |
| `R` | reset |
| `H` | help overlay |
| `ESC` | quit |

## Arduino Uno

Wire one LED per pin. Each LED goes in series with a 220 Ω resistor, and all six share the Uno's GND.

| | Red | Yellow | Green |
|---|---|---|---|
| Lane A | 2 | 3 | 4 |
| Lane B | 5 | 6 | 7 |

Give the Uno its own 9 V adapter. If the Pi's USB cable were its only power, the lights would go dark
when the cable or the Pi fails, instead of returning to the normal cycle.

To upload, open `arduino/ambugreen/ambugreen.ino` in the Arduino IDE, choose the board "Arduino Uno"
and its port, and click Upload. Both lanes show red for 1 s, then the normal cycle runs with no Pi.

To test the messages, run this with the Uno's port in place of `COM3` (Windows) or `/dev/ttyACM0` (Pi):

```powershell
uv run python -c "import serial, time; s = serial.Serial('COM3', 115200); time.sleep(3); [(s.write(b'HB v=test p=B\n'), time.sleep(0.5)) for _ in range(40)]"
```

Within about 7 s lane B turns green. It stays green until the messages stop, then the normal cycle
returns. The LEDs go dark for a moment at the start, because opening the port restarts the Uno.

## Raspberry Pi 4

The Pi program, `ambugreen.pi`, reads both cameras, scores the pictures and sends the Uno a message
every half second.

### Install

Use 64-bit Raspberry Pi OS, with [uv](https://docs.astral.sh/uv/) installed. Clone the whole
repository, because the program needs `config/` and `models/`:

```bash
git clone https://github.com/yessine-hakim/ambugreen.git /home/pi/ambugreen
cd /home/pi/ambugreen
uv sync --no-dev
sudo usermod -aG dialout,video pi
```

Log out and back in, then set these under `pi` in `config/ambugreen.yaml`:

- `camera_a`, `camera_b`: for phones, the stream addresses. For webcams, use the paths that end in
  `-video-index0`, shown by `ls /dev/v4l/by-path/*`. Each path names one USB socket, so always plug a
  lane's webcam into the same one. Plain numbers such as `0` and `2` also work, but if one webcam is
  missing at boot the other can take its number, and its ambulances would turn the wrong lane green.
- `serial_port`: `ls /dev/ttyACM* /dev/ttyUSB*` shows the Uno's port.

Try it by hand, and stop it with Ctrl+C:

```bash
.venv/bin/python -m ambugreen.pi
```

Then make it start at boot and restart after a crash. If your user is not `pi`, first replace `pi` in
`deploy/ambugreen.service` and in the commands above.

```bash
sudo cp deploy/ambugreen.service /etc/systemd/system/
sudo systemctl enable --now ambugreen
journalctl -u ambugreen -f
```

The last command shows the log: cameras and Uno found or lost, each priority change, and every 10 s the
speed and both scores. After changing a setting, run `sudo systemctl restart ambugreen`.

On the Pi, `uv sync` installs `ai-edge-litert` instead of TensorFlow. `model.num_threads: 4` uses all
four cores.

### Camera placement

Each camera must see at least **4 seconds of the toy ambulance's travel** before the stop line, because
the lights need about that long to switch. To find the distance, time the toy over 1 m: at 10 cm/s,
4 seconds is 40 cm. The picture must end at the stop line and show only that camera's lane.

A distant toy looks small, so include some far-away ambulances in your training photos.

### Hardware checklist

| Check | Do | Expect |
|---|---|---|
| 1. Lights alone | Power the Uno with its adapter, Pi unplugged | Lane A green 8 s, yellow 3 s, all red 1 s, then lane B the same |
| 2. Messages | Stop the service (`sudo systemctl stop ambugreen`) and run the message test from [Arduino Uno](#arduino-uno) | Lane B turns green within about 7 s |
| 3. Cameras | Start the service, put the toy ambulance on lane A, then on lane B | The log names the right lane and its light turns green |
| 3b. Early detection | While the other lane is green, send the toy ambulance down the road at its normal speed, 5 times per lane | Its light turns green before it reaches the line, or within about 1 s of it. If not, move the camera so it sees further back |
| 4. Speed | Read "decisions per second" in the log | About 10. Below that, confirming an ambulance takes longer |
| 5a. Camera fails | Unplug one camera | The log says it is lost within a few seconds, and the other lane still gets priority. Plug it back: it reconnects |
| 5b. Cable fails | Unplug the USB cable between Pi and Uno during a priority | After 2 s the lights leave the priority through yellow and return to the normal cycle. Plug it back: the Pi reconnects |
| 5c. Program fails | `sudo systemctl kill -s KILL ambugreen` | The log shows it starting again, and the lights restart with both lanes red |

## Repository layout

| Path | What |
|---|---|
| `config/ambugreen.yaml` | every threshold and timing (decision, Uno, Pi, model, simulation) |
| `src/ambugreen/` | runtime: `classifier.py` (int8 TFLite scorer), `decision.py` (Pi confirm / release), `protocol.py` (serial line), `uno.py` (light state machine) |
| | data: `curate.py` (dataset), `split.py` (the notebook's test split) |
| | simulation: `simulation.py` (entry point and keys), `sim_world.py`, `sim_scenarios.py`, `sim_caption.py`, `sim_draw.py` |
| | Raspberry Pi: `pi.py` (main loop), `camera.py`, `serial_link.py` |
| `arduino/ambugreen/` | the Uno sketch: `traffic_rules.h` (`uno.py` in C++), `ambugreen.ino` (pins and serial) |
| `deploy/ambugreen.service` | starts the Pi program at boot |
| `tests/` | one folder per module |
| `notebooks/ambugreen_mobilenet_simulation.ipynb` | train MobileNetV2, export int8, evaluate, run the simulation |
| `models/` | the exported int8 model |
| `data/` | re-labelled toy maquette dataset, see `data/README.md` |
| `docs/` | vision model design, simulation demo design, Pi and Arduino design, and their implementation plans |
| `simulation/` | earlier 4-way ResNet-18 simulation (kept as is) |
