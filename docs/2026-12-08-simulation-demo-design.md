# Simulation demo: design

Date: 2026-12-08. Branch: `feature/mobilenet-maquette-simulation`.

## Intent

The 2-lane Pygame simulation (`src/ambugreen/simulation.py`) already runs the real Pi decision
logic (`decision.py`), the serial line (`protocol.py`) and the Uno state machine (`uno.py`), with
the int8 model scoring each camera frame. It works, but it looks like a debug view and its keys are
test-bench keys (kill the Pi, lose a stream).

We want it to be two things:

- **A demo for the jury**: it must look good and tell its story on screen, so someone who has never
  seen the code understands what happens and why.
- **A way for us to test the model**: the cameras show photos the model never trained on, and the
  scores on screen are the real model output on those photos.

## Goals

- Look A from the mockups: a realistic top-down city crossing, with sidewalks, crosswalks,
  buildings, trees, lane markings, lit traffic lights and a siren glow around the ambulance.
- Better cars: sedan, hatchback, taxi, van and ambulance, each drawn from simple shapes. Each has a
  body with a drop shadow, front and rear windows, a roof, headlights, tail lights and mirrors.
  Tail lights brighten when a car brakes. Colours are random from a small set. The ambulance is
  white with a red cross on the roof, a light bar that alternates red and blue, and a pulsing ring.
- A right-hand panel showing, for each lane:
  - the camera photo
  - the label and score with a bar
  - the confirm state
  - the light

  It also shows the Pi → Uno line, the Uno phase, the run statistics, the scenario name, the speed
  and a "H for help" hint.
- A caption at the top of the crossing that narrates what is happening in plain words.
- Keys:

  | Key | Action |
  |---|---|
  | `A` / `B` | send an ambulance down lane A / B |
  | `1`–`4` | reset and start a scenario |
  | `SPACE` | pause |
  | `N` | step one tick while paused |
  | `+` / `-` | speed up / down through ×0.5, ×1, ×2, ×4 |
  | `R` | reset (same scenario, or free play) |
  | `H` | help overlay listing every key |
  | `ESC` | quit |

- Four scenarios. Each one resets the world and plays a scripted story:
  1. **Quiet road**: one ambulance on lane A, almost no traffic. The Pi confirms it and the green
     holds for it.
  2. **Rush hour**: lane B starts with a long queue at its red light and an ambulance behind the
     queue. Lane B gets priority, the queue drives off, and the ambulance follows.
  3. **Ambulance on the red lane**: an ambulance on lane B while lane A has green. This shows the
     hand-over: A yellow → all red → B green.
  4. **Back to back**: two ambulances on lane A. The second one reaches the camera during the 10 s
     cool-down that follows the first one's release. The caption shows the cool-down, then the
     second ambulance is served, either by the normal cycle or once the cool-down ends.
- An end card when a scenario finishes or the run's time is up. It shows:
  - ambulances given priority, out of those seen
  - mean wait for green
  - false greens
  - the model's hits and misses on the distinct photos it was shown

  Any key closes it.
- The cameras show **test-split photos only**: an ambulance photo while an ambulance is in the
  camera zone, otherwise a normal photo.
- A standalone entry point: `uv run python -m ambugreen.simulation [--scenario N]`. It loads the
  committed int8 model and the test split.

## Non-goals

- **Test-bench scenarios**, ruled out by the user: Pi crash, camera drop-out, ambulances on both
  lanes at once, a garbled serial line. The `K` and `L` keys and their world fields are removed.
  The Uno's heartbeat timeout stays in `uno.py` and its tests; the demo just doesn't trigger it.
- Rendering the simulated road as the camera image. A camera frame stays a dataset photo.
- Night mode, sound, another engine, retraining, editing or re-running the notebook.

## Anti-goals

- A demo that looks good but lies. Every light change must come from the real `PriorityDecider` and
  `UnoController`, and every score from the real model on a test photo. Scenarios only schedule
  vehicles; they never force a light.
- Showing training photos to the model. That would inflate what the jury sees.

## Constraints

- uv only (`uv run`, `uv add`). Format and lint with ruff. Tests go under `tests/<functionality>/`.
- Settings and tunable values go in `config/ambugreen.yaml` through the pydantic settings classes
  (`FiniteFloat` for floats). Drawing geometry stays as module constants: it is presentation, not
  behaviour to tune.
- No nested functions or closures, no `match` or if/elif chains dispatching over kinds. Use a
  registry dict instead: scenarios, key actions and car painters are all registries.
- The notebook keeps working unchanged. It calls
  `run_simulation(SimConfig(duration_s, headless, gif_path, seed, ambulance_every_s), scorer, ambulance_images, normal_images)`.
  That call and its positional fields stay valid; new fields get defaults.
- Python 3.11–3.13, Pygame ≥ 2.6.

## Approaches

**Test split source.**
- **(a) Chosen:** a `split.py` module that repeats the notebook's split:
  - `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=model.seed)`, grouped by photo
    (`stem.rsplit("_", 1)[0]`)
  - folds 0–2 are test, 3–5 are val, the rest train

  A test pins its output to the notebook's numbers: 138 test images, 39 ambulance and 99 normal.
  The notebook is untouched, and if the two ever drift apart, the test fails.
- **(b) Rejected:** the notebook saves `test_split.csv`. It would need the notebook edited and
  re-run, which retrains and changes the committed model.

**Code layout.**
- **(a) Chosen:** split `simulation.py` (469 lines) by concern.
- **(b) Rejected:** keep one file. It would reach about 1,000 lines.

Pygame stays. Another engine would throw away working code.

## Design

| File | Concern |
|---|---|
| `split.py` | `load_test_split(dataset_dir, seed, n_splits, test_folds) -> SplitImages(ambulance, normal)` (not named `test_*`, so pytest never collects it) |
| `sim_world.py` | `World`, `Vehicle`, spawning, movement, camera / heartbeat steps, metrics, `SimReport` |
| `sim_scenarios.py` | `Scenario` data and the `SCENARIOS` registry (keys 1–4) |
| `sim_caption.py` | `caption(world) -> str`, a pure function of the world state |
| `sim_draw.py` | scenery, car painters registry, lights, panel, caption bar, help overlay, end card |
| `simulation.py` | orchestration: `SimConfig`, `run_simulation`, key registry, speed / step / reset, `main()` |

Key decisions:

- **Vehicle kinds.** A `VehicleKind` StrEnum lives in `schema.py`: SEDAN, HATCHBACK, TAXI, VAN,
  AMBULANCE. Each kind has its own length, and spacing uses the vehicle's own length, not one
  constant.
- **Braking.** A vehicle is braking when it moved less than half its free-flow distance this tick.
  The flag only drives its tail lights.
- **Scenarios are data, not code.** A scenario holds:
  - a name
  - a traffic interval
  - per-lane queues to pre-fill at the stop line
  - timed ambulance spawns `(at_s, lane)`
  - a duration

  Free play (no scenario) keeps today's behaviour: ambulances alternate lanes every
  `ambulance_every_s`. A scenario is finished once every scheduled ambulance has left the map.
- **Speed.** Speed steps come from config. ×0.5 runs one step every other frame; ×2 and ×4 run 2 or
  4 steps per frame. Display stays at `tick_hz`.
- **Hits and misses.** For every distinct photo shown, the label is known: it came from the
  ambulance list or the normal list. A hit is score ≥ `trigger_threshold` on an ambulance photo, or
  score < `trigger_threshold` on a normal photo.
- **Headless runs.** Headless runs (tests, the notebook's GIF) never wait on the end card or on
  keys.
- **New config, `simulation` group:**
  - `speed_steps: [0.5, 1, 2, 4]`
  - `demo_duration_s: 3600`
  - `demo_ambulance_every_s: 30`
  - `demo_seed: 1`
- **New config, `data` group:** `split_folds: 20`, `test_folds: 3` (val folds are not needed here).
- **Free play's default camera image.** With nothing in its zone, a lane's camera shows the first
  normal test photo (lane A) or the last one (lane B), as today.

## Left to the builder

- Exact colours, pixel sizes of the scenery, fonts (Segoe UI, falling back to Pygame's default).
- The exact caption wording, within the states listed in the plan.
- The scenario timings, within what each scenario's test asserts.
