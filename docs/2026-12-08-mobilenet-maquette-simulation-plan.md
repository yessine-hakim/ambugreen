# MobileNetV2 maquette model and 2-lane simulation: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the ResNet-18 / real-photo / 4-way-crossroad prototype with what the
vision design describes: a MobileNetV2 int8 classifier trained on re-labelled toy-maquette
photos, and a 2-lane simulation that runs the real Pi decision logic and the Uno light
logic against each other over a simulated serial line.

**Architecture:** A small Python package `ambugreen` holds everything that will later run
on the Pi or be ported to the Uno sketch: settings, the per-lane decision logic, the serial
line format, the Uno state machine, and the TFLite classifier wrapper. One notebook trains
and exports the model, then runs the Pygame simulation built on that package. Logic is
tested with pytest. The notebook and Pygame drawing are checked by running them.

**Tech Stack:** Python 3.13, uv, TensorFlow/Keras 2.21 (MobileNetV2, TFLite int8), Pygame,
pydantic + pydantic-settings (YAML), scikit-learn, matplotlib, pytest, ruff.

**Spec:** `docs/2026-11-27-ambulance-vision-model-design.md`. Light timings and the
heartbeat come from the cahier des charges section 3, as quoted below.

## Global Constraints

- Two lanes, A and B. Each camera sees only its own approach, and its frame ends at the stop line.
- Classes: AMBULANCE / NORMAL. Fire and police vehicles are NORMAL.
- Model: MobileNetV2, ImageNet weights, input 224×224 RGB, α = 0.35 by default, 2-class softmax head, full int8 TFLite, calibrated on real training images.
- Pi decision: confirm after 3 consecutive frames ≥ trigger threshold. Release after the score has stayed below the release threshold for 3 s. First lane confirmed wins. 10 s cool-down per lane after a release. A lane whose stream is lost never requests priority.
- Pi → Uno: one line every 0.5 s, which is both the heartbeat and the state.
- Uno: on a priority request, yellow 3 s for the other lane, all-red 1 s, then green for the ambulance lane. Green is capped at 30 s. With no heartbeat for 2 s, return to the normal cycle through yellow.
- Normal cycle (Claude's call, in YAML): green 8 s, yellow 3 s, all-red 1 s per lane.
- All tunable values live in `config/ambugreen.yaml`, read by a pydantic `BaseSettings`. No module-level constants.
- Commits are Conventional Commits with no issue number (none exists yet) and no attribution trailer. Work on branch `feature/mobilenet-maquette-simulation`.
- The old `simulation/` notebook, data and model stay untouched.

## Review Focus

1. Pi heartbeat stops during a priority green → the Uno ends the green through yellow within 2 s + 3 s + 1 s, then runs the normal cycle (Task 3 test).
2. The ambulance is still seen after the 30 s cap → the Uno ends the green and does not grant that lane again until its request drops (Task 3 test).
3. The active lane's camera stream is lost → priority drops at once (Task 2 test).
4. Both lanes confirm an ambulance → the first confirmed wins, and the second gets priority after the release only if it is still seen and not cooling down (Task 2 test).
5. A garbled serial line → it is ignored and does not count as a heartbeat (Task 3 test).

## File structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | uv project, dependencies, pytest and ruff config |
| `config/ambugreen.yaml` | All tunable values |
| `src/ambugreen/settings.py` | `project_root()`, settings models, `get_settings()` |
| `src/ambugreen/schema.py` | `Lane`, `Light`, `PiMessage` |
| `src/ambugreen/exceptions.py` | `ProtocolError`, `DatasetError` |
| `src/ambugreen/decision.py` | `PriorityDecider`: the per-lane confirm/release/cool-down logic plus arbitration |
| `src/ambugreen/protocol.py` | `encode_message`, `decode_message` |
| `src/ambugreen/uno.py` | `UnoController`: the state machine the `.ino` sketch will copy |
| `src/ambugreen/classifier.py` | `TfliteClassifier`: image → ambulance score |
| `src/ambugreen/curate.py` | Copies reviewed images from the Roboflow export into `data/maquette/` |
| `src/ambugreen/simulation.py` | Pygame 2-lane world, wiring decider ↔ serial ↔ Uno, metrics, GIF |
| `data/labels.csv` | Reviewed label for every kept image |
| `data/maquette/{ambulance,normal}/` | The curated dataset (CC BY 4.0, attributed in `data/README.md`) |
| `notebooks/ambugreen_mobilenet_simulation.ipynb` | Train → int8 → evaluate → simulate |
| `tests/<area>/test_*.py` | One folder per area |

---

### Task 1: Project scaffold and settings

**Files:**
- Create: `pyproject.toml`, `config/ambugreen.yaml`, `src/ambugreen/__init__.py`, `src/ambugreen/settings.py`, `src/ambugreen/schema.py`, `src/ambugreen/exceptions.py`, `.gitignore`
- Test: `tests/settings/test_settings.py`

**Interfaces:**
- Produces:
  - `project_root() -> Path`: walks up from the current file until it finds `pyproject.toml`.
  - `get_settings() -> Settings`: module-level singleton guarded by a `Lock`, plus `reset_settings() -> None`.
  - `Settings` fields: `model: ModelSettings` (`input_size: int`, `alpha: FiniteFloat`, `epochs_head: int`, `epochs_finetune: int`, `batch_size: int`, `seed: int`, `tflite_path: Path`), `data: DataSettings` (`dataset_dir: Path`, `labels_csv: Path`), `decision: DecisionSettings` (`trigger_threshold`, `release_threshold`, `release_after_s`, `cooldown_s`: FiniteFloat; `confirm_frames: int`), `uno: UnoSettings` (`normal_green_s`, `yellow_s`, `all_red_s`, `max_priority_s`, `heartbeat_timeout_s`: FiniteFloat), `pi: PiSettings` (`heartbeat_period_s: FiniteFloat`, `fps: int`).
  - `Lane(StrEnum)`: `A = "A"`, `B = "B"`. `Light(StrEnum)`: `RED`, `YELLOW`, `GREEN`.
  - `PiMessage`: `@dataclass(frozen=True, slots=True)` with `model_version: str` and `priority: Lane | None`.

- [ ] **Step 1:** Write `pyproject.toml` (`requires-python = ">=3.11,<3.14"`, src layout, deps: tensorflow, pygame, pillow, numpy, scikit-learn, matplotlib, pydantic, pydantic-settings, pyyaml, jupyter, nbconvert; dev group: pytest, ruff), then run `uv sync`. Expected: `.venv` created, exit 0.
- [ ] **Step 2:** Write `config/ambugreen.yaml` with the Global Constraints values: thresholds 0.5 (trigger) and 0.3 (release), `confirm_frames: 3`, `release_after_s: 3`, `cooldown_s: 10`; Uno 8 / 3 / 1 / 30 / 2; Pi 0.5 s and 10 fps; model 224, 0.35, 10 + 5 epochs, batch 32, seed 42, `models/ambulance_mobilenetv2_int8.tflite`.
- [ ] **Step 3: Failing test.** `test_loads_yaml_values` asserts `get_settings().decision.confirm_frames == 3` and `get_settings().uno.yellow_s == 3.0`. `test_rejects_nan` checks that loading YAML with `trigger_threshold: .nan` raises `pydantic.ValidationError`. Run `uv run pytest tests/settings -v`. Expected: FAIL (import error).
- [ ] **Step 4:** Implement `settings.py`, `schema.py` and `exceptions.py` as listed. Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `build: add uv project, settings and shared types`.

### Task 2: Pi decision logic

**Files:**
- Create: `src/ambugreen/decision.py`
- Test: `tests/decision/test_decision.py`

**Interfaces:**
- Consumes: `DecisionSettings`, `Lane`.
- Produces: `PriorityDecider(settings: DecisionSettings)` with `update(now_s: float, scores: dict[Lane, float | None]) -> Lane | None`. It returns the lane that currently holds priority. A `None` score means the stream is lost.

- [ ] **Step 1: Failing tests** (settings from Task 1 defaults; frames every 0.1 s):
  - `test_confirms_after_three_frames`: scores 0.9, 0.9 → `None`; third 0.9 → `Lane.A`.
  - `test_single_low_frame_resets_confirmation`: 0.9, 0.9, 0.1, 0.9, 0.9 → `None`.
  - `test_releases_after_three_seconds_low`: after confirming, 0.1 for 2.9 s → still `Lane.A`; at 3.0 s → `None`.
  - `test_cooldown_blocks_reconfirm`: confirm, release at t, scores 0.9 from t to t + 9.9 → `None`; confirmed again after t + 10.
  - `test_first_confirmed_wins_then_handover`: A confirms first, B confirms later → `Lane.A`. A releases while B is still 0.9 → `Lane.B`.
  - `test_lost_stream_drops_priority`: A active, then `scores[Lane.A] = None` → `None` on that frame.
  Run `uv run pytest tests/decision -v`. Expected: FAIL.
- [ ] **Step 2:** Implement it. Per-lane state is `consecutive_high: int`, `confirmed: bool`, `low_since: float | None`, `cooldown_until: float`. Each lane's state lives in a `LaneTracker` class with its own `update` method, and `PriorityDecider` arbitrates. Run the tests. Expected: PASS.
- [ ] **Step 3:** Commit `feat(decision): add per-lane confirm, release and priority arbitration`.

### Task 3: Serial line format and Uno state machine

**Files:**
- Create: `src/ambugreen/protocol.py`, `src/ambugreen/uno.py`
- Test: `tests/protocol/test_protocol.py`, `tests/uno/test_uno.py`

**Interfaces:**
- Consumes: `PiMessage`, `Lane`, `Light`, `UnoSettings`, `ProtocolError`.
- Produces:
  - `encode_message(msg: PiMessage) -> str` returns `"HB v=<model_version> p=<A|B|->\n"`.
  - `decode_message(line: str) -> PiMessage` raises `ProtocolError` on anything else.
  - `UnoController(settings: UnoSettings)` with `on_line(now_s: float, line: str) -> None`, `update(now_s: float) -> None`, and the read-only property `lights -> dict[Lane, Light]`.
  - Design note (Claude's call): one priority field instead of a flag per lane, so two lanes can never both be flagged.

- [ ] **Step 1: Failing tests.**
  - Protocol: `test_round_trip` for `p=A`, `p=B` and `p=-`. `test_garbage_raises` for `"HB v=1 p=C\n"` and `"hello\n"`.
  - Uno, driven with `update()` every 0.1 s:
    - `test_normal_cycle`: A green for 8 s, then yellow 3 s, all-red 1 s, B green, and so on.
    - `test_priority_sequence_from_other_green`: during A green, `p=B` → A yellow for 3 s, both red for 1 s, then B green.
    - `test_priority_held_then_released_through_yellow`: B stays green while `p=B` repeats; after `p=-`, B yellow for 3 s, then all-red, then normal.
    - `test_cap_at_30s_and_no_regrant_until_request_drops`: `p=B` for 40 s → B leaves green by 30 s and is not granted again while `p=B` continues. After one `p=-`, a new `p=B` is granted.
    - `test_heartbeat_loss_returns_to_normal`: priority B, then no lines → B yellow starts at 2.0 s after the last line.
    - `test_garbage_line_is_not_a_heartbeat`: priority B, then only garbled lines for 2.1 s → same as heartbeat loss.
  Run `uv run pytest tests/protocol tests/uno -v`. Expected: FAIL.
- [ ] **Step 2:** Implement `protocol.py`, then `uno.py`. The phase is a small `Enum` (`NORMAL_GREEN_A`, …, `PRIO_CLEARING`, `PRIO_ALL_RED`, `PRIO_GREEN`, `PRIO_EXIT_YELLOW`, `PRIO_EXIT_ALL_RED`), and the timings come from a table of phases, not if/elif chains. Run the tests. Expected: PASS.
- [ ] **Step 3:** Commit `feat(uno): add serial line format and traffic light state machine`.

### Task 4: Curate the maquette dataset

**Files:**
- Create: `src/ambugreen/curate.py`, `data/labels.csv`, `data/README.md`, `data/maquette/{ambulance,normal}/*`
- Test: `tests/curate/test_curate.py`

**Interfaces:**
- Consumes: `DatasetError`.
- Produces: `curate(export_dir: Path, labels_csv: Path, out_dir: Path) -> dict[str, int]` copies each listed image into `out_dir/<label>/` and returns counts per label. It raises `DatasetError` for an unknown label or a missing file. `labels.csv` columns: `source,label`, where `source` is relative to the export root and `label ∈ {ambulance, normal}`. Rows not listed are dropped.

- [ ] **Step 1: Review the export at `D:\Everything\ESPRIT\4IA\Robotics\smart-traffic-light`** with contact sheets, and write `data/labels.csv`:
  - 2-lane toy-road `.jpg` photos (Ambulance, images, object folders): label each one by eye. `ambulance` if a toy ambulance is visible.
  - `WIN_*` multi-lane photos: `normal`, after checking all of them on contact sheets for any ambulance.
  - Single toy-car close-ups (Cars): `normal`.
  - Emergency: per image. Toy ambulance → `ambulance`, anything else → `normal`.
  - Drop Motor, Non-Cars, `==============================`, real-street photos and catalogue montages.
  Check: every row's file exists. Report the counts per label.
- [ ] **Step 2: Failing tests** with tmp dirs: `test_copies_by_label` (2 rows → counts `{"ambulance": 1, "normal": 1}`, files present), `test_unknown_label_raises`, `test_missing_file_raises`. Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `curate`. Run the tests. Expected: PASS. Then run `uv run python -m ambugreen.curate <export> data/labels.csv data/maquette`. Expected: counts match Step 1.
- [ ] **Step 4:** In `data/README.md`, credit the source as CC BY 4.0: "Smart Traffic light" by Traffic Classification, Roboflow Universe, v6. Commit `feat(data): add re-labelled toy maquette dataset`.

### Task 5: TFLite classifier wrapper

**Files:**
- Create: `src/ambugreen/classifier.py`
- Test: `tests/classifier/test_classifier.py`

**Interfaces:**
- Produces: `TfliteClassifier(model_path: Path, num_threads: int = 1)` with `score(image: PIL.Image.Image) -> float`, the ambulance probability in [0, 1]. It resizes to the model's input size, quantizes using the input tensor's scale and zero point, and dequantizes the output. Class index 0 = ambulance, 1 = normal. `version -> str` is the first 8 hex characters of the model file's sha256.

- [ ] **Step 1: Failing test.** `test_scores_in_unit_range` builds a tiny Keras model (input 32×32×3, GAP, Dense(2, softmax)), converts it to full int8 with random calibration, writes it to `tmp_path`, and asserts that `0.0 <= score(random image) <= 1.0` and that `len(version) == 8`. Run it. Expected: FAIL.
- [ ] **Step 2:** Implement it with `tf.lite.Interpreter`. Run it. Expected: PASS.
- [ ] **Step 3:** Commit `feat(classifier): add int8 tflite ambulance scorer`.

### Task 6: 2-lane Pygame simulation

**Files:**
- Create: `src/ambugreen/simulation.py`
- Test: `tests/simulation/test_simulation.py`

**Interfaces:**
- Consumes: `get_settings()`, `PriorityDecider`, `encode_message`, `UnoController`, `TfliteClassifier`, `Lane`, `Light`.
- Produces:
  - `SimConfig` (frozen, slots): `duration_s: float`, `headless: bool`, `gif_path: Path | None`, `seed: int`, `ambulance_every_s: float`.
  - `run_simulation(config: SimConfig, scorer: Callable[[Path], float], ambulance_images: list[Path], normal_images: list[Path]) -> SimReport`.
  - `SimReport` (frozen, slots): `ambulances: int`, `false_greens: int`, `mean_delay_s: float | None`, where delay is the time from an ambulance entering the camera zone to the first `p=<lane>` line sent.
- World: two one-way roads crossing at right angles. Lane A runs west → east, lane B south → north. Each lane has a camera zone ending at its stop line, and three LEDs drawn per lane. Vehicles carry one image each (ambulance or normal), stop on red or yellow before the line, and queue.
- Camera frame per lane at `pi.fps`: the image of an ambulance in the zone if there is one, else the nearest vehicle's image, else a fixed normal image for that lane. Scores are cached per image path.
- Every `pi.heartbeat_period_s` the decider's output is encoded and given to `UnoController.on_line`. Uno lights drive the vehicles.
- Keys: `A` / `B` spawn an ambulance on that lane, `K` stops the Pi heartbeat (crash test), `L` toggles a lost stream on lane A, `SPACE` pauses, `ESC` quits. A side panel shows each lane's camera image, score, decider state, the last serial line, the Uno phase, and the metrics.

- [ ] **Step 1: Failing test.** `test_headless_run_grants_ambulance_and_no_false_green` runs 60 s headless with a fake scorer (ambulance image paths → 0.95, others → 0.05) and asserts `report.ambulances >= 1`, `report.false_greens == 0`, and `report.mean_delay_s < 1.0`. Run it. Expected: FAIL.
- [ ] **Step 2:** Implement it. Drawing, world update and metrics are separate module-level functions called in order by `run_simulation`. Run the test. Expected: PASS.
- [ ] **Step 3:** Commit `feat(simulation): add 2-lane pygame simulation driven by the real logic`.

### Task 7: Notebook (train → int8 → evaluate → simulate)

**Files:**
- Create: `notebooks/ambugreen_mobilenet_simulation.ipynb`, `models/.gitkeep`
- Modify: `README.md` (how to run)

**Interfaces:**
- Consumes everything above. Writes `settings.model.tflite_path`.

- [ ] **Step 1:** Build the notebook with these sections:
  1. Setup.
  2. Dataset counts and sample grid.
  3. Stratified 70/15/15 split, seed 42.
  4. MobileNetV2 α / 224, frozen head training, then fine-tune the top 20 layers at 1e-4.
  5. Curves.
  6. Float test metrics: report and confusion matrix, AMBULANCE first.
  7. Int8 export calibrated on 300 training images.
  8. Int8 vs float on the same test set, plus file size and CPU ms per image.
  9. Headless 60 s simulation with the int8 `TfliteClassifier` scoring the test images, a printed `SimReport`, and an inline GIF.
  10. The interactive simulation cell.
  11. Limits (the split is not by day, and these are not our cameras).
- [ ] **Step 2:** Run `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/ambugreen_mobilenet_simulation.ipynb` with the interactive cell skipped (guarded by `RUN_INTERACTIVE = False`). Expected: exit 0, the `.tflite` written, the metrics printed, the GIF shown.
- [ ] **Step 3:** Run `uv run pytest -q` and `uv run ruff check . && uv run ruff format --check .`. Expected: all pass.
- [ ] **Step 4:** Commit `feat(notebook): add mobilenet training and 2-lane simulation notebook`, with the executed outputs and the `.tflite` model.
