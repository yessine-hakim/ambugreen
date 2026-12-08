# ambugreen
AmbuGreen : feu vert prioritaire pour les ambulances par TinyML (Raspberry Pi 4 + Arduino Uno)

## Layout

| Path | What |
|---|---|
| `docs/` | vision model design and the implementation plan |
| `config/ambugreen.yaml` | every threshold and timing (decision, Uno, Pi, model, simulation) |
| `src/ambugreen/` | `decision.py` (Pi confirm/release), `protocol.py` (serial line), `uno.py` (light state machine), `classifier.py` (int8 TFLite scorer), `curate.py` (dataset), `split.py` (the notebook's test split), `simulation.py` (demo entry point and keys), `sim_world.py` / `sim_scenarios.py` / `sim_caption.py` / `sim_draw.py` (simulation logic, scenarios, caption, drawing) |
| `data/` | re-labelled toy maquette dataset, see `data/README.md` |
| `notebooks/ambugreen_mobilenet_simulation.ipynb` | train MobileNetV2, export int8, evaluate, run the simulation |
| `models/` | the exported int8 model |
| `simulation/` | earlier 4-way ResNet-18 simulation (kept as is) |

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
- A missed frame does not mean a missed ambulance: the Pi confirms after 3 frames in a row at 0.5 or above.
- Headless 60 s simulation: 3 ambulances served, 0 false greens, 0.6 s mean delay.

Limits: 39 ambulance test photos is small (one photo moves recall by about 2.5 points), every photo
comes from the maquette, so real cameras and lighting may score differently, and one test photo
labelled normal shows a toy ambulance.

## Run

```powershell
uv sync
uv run pytest -q
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/ambugreen_mobilenet_simulation.ipynb
```

### Simulation demo

```powershell
uv run python -m ambugreen.simulation
uv run python -m ambugreen.simulation --scenario 3
```

A 2-lane crossing driven by the real Pi decision logic and Uno state machine. Each lane camera shows
a photo from the notebook's test split (photos the model never trained on), scored live by the
committed int8 model.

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

### Raspberry Pi 4

Use 64-bit Raspberry Pi OS. On 64-bit ARM Linux, `uv sync` installs `ai-edge-litert` instead of TensorFlow, and `TfliteClassifier` loads the int8 model with it. `model.num_threads: 4` in `config/ambugreen.yaml` uses all four cores. Camera frames must be RGB: OpenCV gives BGR, so convert them before scoring.
