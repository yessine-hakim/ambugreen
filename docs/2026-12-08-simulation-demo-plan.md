# Simulation Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the 2-lane Pygame simulation into a jury demo. It gets a realistic city look, better
cars, a narrating caption, demo keys, four scripted scenarios and an end card. The cameras are fed
only by test-split photos.

**Architecture:** `simulation.py` is split by concern:

| Module | Concern |
|---|---|
| `sim_world.py` | state and step functions |
| `sim_scenarios.py` | scenario data |
| `sim_caption.py` | the narration |
| `sim_draw.py` | Pygame drawing |
| `simulation.py` | orchestration, keys, entry point |

A new `split.py` rebuilds the notebook's test split. The real `PriorityDecider` and `UnoController`
still drive every light.

**Tech Stack:** Python 3.11–3.13, uv, Pygame ≥ 2.6, pydantic-settings + YAML, scikit-learn,
pytest, ruff.

**Spec:** `docs/2026-12-08-simulation-demo-design.md`

## Global Constraints

- **Tooling and commits:**
  - uv only: `uv run pytest`, `uv run ruff format`, `uv run ruff check`. Never pip.
  - Lint with explicit paths: `uv run ruff check src tests tests/simulation`. pyproject's
    `extend-exclude = ["simulation"]` also matches the `tests/simulation/` directory, and
    explicit paths bypass it. Do not edit pyproject.
  - Commits use Conventional Commits, `<type>(<scope>): <summary>`, with no `Co-Authored-By` or
    any Claude attribution. Commit on the current branch `feature/mobilenet-maquette-simulation`.
    Never push.
- **Settings:** tunable values live in `config/ambugreen.yaml` and the pydantic classes in
  `settings.py`, with `FiniteFloat` for floats. Drawing geometry stays as module constants.
- **Code style:**
  - No nested `def`s, closures or local helpers.
  - No `match` or if/elif chains dispatching over kinds: use registry dicts.
  - Annotate return types.
  - Shared inputs go in `@dataclass(frozen=True, slots=True)`.
- **Tests:** they live in `tests/<functionality>/test_*.py`. No `src` function or class is named
  `test_*` or `Test*`, so pytest never collects imports by mistake.
- **Notebook compatibility:** the notebook must keep working without edits to its code cells. It
  imports `from ambugreen.simulation import SimConfig, run_simulation` and calls:
  - `SimConfig(duration_s=60, headless=True, gif_path=GIF, seed=CFG.seed, ambulance_every_s=20)`
  - `SimConfig(duration_s=600, headless=False, gif_path=None, seed=1, ambulance_every_s=30)`
  - `run_simulation(config, scorer, ambulance_images, normal_images)`
- **No lying demo:** scenarios only schedule vehicles. They never set lights, scores or decider
  state.
- **Removed keys:** `K` (kill Pi) and `L` (lose stream) are removed, along with
  `World.pi_alive` and `World.lost_stream_a`.

## Review Focus

1. **Pressing `1`–`4` or `R` mid-run.** The reset must fully rebuild the world, with a fresh
   decider, Uno, vehicles and statistics, and leave no ambulance pending from the previous run.
   Tested in Task 6 (`test_reset_rebuilds_world`).
2. **`N` while not paused.** It must do nothing, not double-step. Tested in Task 6
   (`test_step_key_only_works_when_paused`).
3. **Speed key past either end.** It must clamp at ×0.5 and ×4, never fail with an IndexError.
   Tested in Task 6 (`test_speed_clamps`).
4. **An empty `normal_images` list.** Free-play's default camera image would fail with an
   IndexError. `make_world` raises `DatasetError` with a clear message instead. Tested in Task 2
   (`test_make_world_rejects_empty_normal_images`).
5. **A scenario whose ambulance never reaches the camera** (e.g. blocked spawn). The run must still
   end at `duration_s`, never hang. Tested in Task 3 (`test_scenario_run_ends_at_duration`).

---

### Task 1: Test-split loader

**Files:**
- Create: `src/ambugreen/split.py`
- Modify: `src/ambugreen/schema.py`
- Modify: `src/ambugreen/settings.py` (`DataSettings`)
- Modify: `config/ambugreen.yaml` (`data`)
- Test: `tests/split/test_split.py`

**Interfaces:**
- Produces:
  - `schema.SplitImages`: `@dataclass(frozen=True, slots=True)` with `ambulance: list[Path]` and
    `normal: list[Path]`, each sorted.
  - `split.load_test_split(dataset_dir: Path, seed: int, n_splits: int, test_folds: int) -> SplitImages`
  - `DataSettings.split_folds: int = 20` and `DataSettings.test_folds: int = 3`. They are in the
    YAML as `split_folds: 20` and `test_folds: 3`.

- [ ] **Step 1: Write the failing tests.** They use the real committed `data/maquette` and
  `get_settings()`.

```python
def test_test_split_matches_notebook_counts() -> None:
    s = get_settings()
    split = load_test_split(project_root() / s.data.dataset_dir, s.model.seed,
                            s.data.split_folds, s.data.test_folds)
    assert (len(split.ambulance), len(split.normal)) == (39, 99)

def test_test_split_is_deterministic() -> None: ...  # two calls give equal SplitImages

def test_test_split_keeps_photo_halves_together() -> None:
    # every group (stem.rsplit("_", 1)[0]) of a test image has all its images in the test split
```

- [ ] **Step 2:** Run `uv run pytest tests/split -q`. Expected: FAIL, ImportError on
  `ambugreen.split`.
- [ ] **Step 3: Implement `load_test_split`.** Copy the notebook's algorithm exactly. Order
  matters for the fold assignment:
  1. Collect paths: ambulance first (label 0), then normal (label 1), each `sorted(glob("*.jpg"))`.
  2. Group by `p.stem.rsplit("_", 1)[0]`.
  3. Run `StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)`.
  4. The test split is fold `< test_folds`.

  Raise `DatasetError` if either class folder is empty. Add the two settings fields and the YAML
  values.
- [ ] **Step 4:** Run `uv run pytest tests/split tests/settings -q`. Expected: all pass.
- [ ] **Step 5:** Run `uv run ruff format src tests && uv run ruff check src tests tests/simulation`,
  then commit `feat(split): rebuild the notebook's test split for the simulation`.

### Task 2: Extract the world module, add vehicle kinds, drop test-bench keys

**Files:**
- Create: `src/ambugreen/sim_world.py`, holding everything from today's `simulation.py` sections
  "world update" and "Pi side", plus `World`, `Vehicle`, `SimReport`, `make_world`, `step`,
  `report` and the geometry constants used by movement.
- Modify: `src/ambugreen/simulation.py`. It keeps only `SimConfig`, the drawing (moved in Task 5),
  the keys and `run_simulation`, and imports from `sim_world`. The `K` and `L` actions and their
  `World` fields are deleted.
- Modify: `src/ambugreen/schema.py`
- Test: `tests/simulation/test_world.py`. The existing `tests/simulation/test_simulation.py` must
  still pass unchanged.

**Interfaces:**
- **`SimConfig`:** stays in `simulation.py`. `sim_world` must not import `simulation.py`, so
  `make_world` takes the values it uses instead of the config:
  `make_world(scorer, ambulance_images, normal_images, seed: int, ambulance_every_s: float, scenario: Scenario | None = None) -> World`.
  The `scenario` parameter is added in Task 3.
- **`schema.VehicleKind(StrEnum)`:** `SEDAN`, `HATCHBACK`, `TAXI`, `VAN`, `AMBULANCE`.
- **`sim_world.KIND_LENGTH_PX: dict[VehicleKind, int]`:** `{SEDAN: 50, HATCHBACK: 42, TAXI: 50, VAN: 56, AMBULANCE: 60}`.
- **`sim_world.VEHICLE_WIDTH_PX = 28`.**
- **`Vehicle` fields:** `lane, s, speed, image, kind, colour, braking: bool = False, entered_s, delay_s`.
  Add the property `ambulance -> bool`, true when `kind is VehicleKind.AMBULANCE`, and the property
  `length -> int`.
- **Random car kinds:** chosen with `world.rng.choice` over the four non-ambulance kinds. The taxi
  colour is always yellow `(242, 194, 48)`.
- **Spacing:** uses `ahead.s - ahead.length - VEHICLE_GAP_PX`. The spawn-free check uses the
  newcomer's length.
- **`braking`:** set each tick to `moved < 0.5 * speed * dt_s`.
- **`SimReport`:** gains `hits: int = 0` and `misses: int = 0` as its last fields.
- **`model_tally(world: World) -> tuple[int, int]`:** returns `(hits, misses)` over
  `world.score_cache`. A photo's label is ambulance if it is in `world.ambulance_images`. A hit is
  `score >= trigger_threshold` on an ambulance photo, or `score < trigger_threshold` on a normal
  one. `report()` fills it in.
- **`make_world`:** raises `DatasetError("normal_images is empty: the cameras need a normal photo")`
  when `normal_images` is empty.

- [ ] **Step 1: Write the failing tests** in `tests/simulation/test_world.py`:
  - `test_make_world_rejects_empty_normal_images`
  - `test_queued_vehicles_keep_their_own_length_gap`: put a VAN and a HATCHBACK on one lane at a
    red light, step until stopped, assert
    `front.s - back.s >= KIND_LENGTH_PX[front.kind] + VEHICLE_GAP_PX`.
  - `test_stopped_vehicle_is_braking`: a car stopped at the red stop line has `braking is True`,
    and a free-flowing car has `False`.
  - `test_model_tally_counts_hits_and_misses`: give the scorer fixed scores for 2 ambulance and
    2 normal photos (one wrong each), fill `score_cache` through `score_image`, and assert
    `model_tally == (2, 2)`.
- [ ] **Step 2:** Run `uv run pytest tests/simulation -q`. Expected: the new tests FAIL on import,
  and the old test passes.
- [ ] **Step 3:** Move the code into `sim_world.py`, then add the kinds, lengths, braking, tally
  and empty-list check. Delete the `K`/`L` code. The panel text loses those keys.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: everything passes, including the old
  `test_headless_run_grants_ambulance_and_no_false_green`.
- [ ] **Step 5:** Run ruff as in Task 1, then commit
  `refactor(simulation): move world logic to sim_world and add vehicle kinds`.

### Task 3: Scenarios

**Files:**
- Create: `src/ambugreen/sim_scenarios.py`
- Modify: `src/ambugreen/sim_world.py`
- Test: `tests/simulation/test_scenarios.py`

**Interfaces:**
- Consumes: `make_world`, `step`, `report` and `Vehicle` from Task 2.
- Produces:
  - `sim_scenarios.Scenario`, a `@dataclass(frozen=True, slots=True)` with these fields:
    - `name: str`
    - `car_every_s: float | None`: `None` means no random traffic.
    - `queues: tuple[tuple[Lane, int], ...]`: cars standing at the stop line at t = 0.
    - `ambulances: tuple[tuple[float, Lane], ...]`: spawn time in seconds, and lane.
    - `duration_s: float`
  - `SCENARIOS: dict[int, Scenario]`, keyed `1`–`4`. The names are `"Quiet road"`,
    `"Rush hour"`, `"Ambulance on the red lane"` and `"Back to back"`. Timings are the builder's
    call within the tests below.
  - New `World` fields: `scenario: Scenario | None`, `car_every_s: float | None` and
    `ambulance_schedule: list[tuple[float, Lane]]`. Free play fills the schedule lazily, as today,
    by alternating lanes every `ambulance_every_s`.
  - `scenario_finished(world: World) -> bool`: true when the world has a scenario, its schedule is
    empty, and no ambulance remains on the map.
  - `run_headless(world: World, duration_s: float) -> SimReport`: steps until `duration_s` or
    `scenario_finished`. `run_simulation`'s headless path uses it from Task 6 on.
- Queues pre-fill as random cars placed back from `STOP_S` with their own length plus the gap. The
  Uno starts with lane A green, so a lane B queue waits at red.

- [ ] **Step 1: Write the failing tests.** Each one runs `run_headless` with `fake_scorer` (0.95
  for ambulance photos, 0.05 otherwise; reuse the fixture from `test_simulation.py` by moving it
  into `tests/simulation/conftest.py`).
  - `test_every_scenario_serves_its_ambulances`: parametrized over 1–4. Assert
    `report.ambulances == len(scenario.ambulances)`, `report.false_greens == 0`, and
    `scenario_finished(world)`.
  - `test_rush_hour_ambulance_waits_behind_queue`: in scenario 2, at least 4 queued cars on
    lane B, and the ambulance's first camera-zone entry comes before any lane B green.
  - `test_red_lane_scenario_hands_over_through_yellow_and_all_red`: in scenario 3, record
    `uno.phase` every tick and assert that `PRIO_CLEARING`, `PRIO_ALL_RED` and `PRIO_GREEN` appear
    in that order.
  - `test_back_to_back_second_ambulance_hits_cooldown`: in scenario 4, when the second ambulance
    enters the zone, `decider.trackers[Lane.A].cooldown_until > now_s`. The run still finishes.
  - `test_scenario_run_ends_at_duration`: a `Scenario` whose ambulance spawns after `duration_s`.
    `run_headless` returns at `duration_s` with `report.ambulances == 0`.
- [ ] **Step 2:** Run `uv run pytest tests/simulation/test_scenarios.py -q`. Expected: FAIL on
  import.
- [ ] **Step 3:** Implement the scenario data and the world support (schedule, queues, traffic
  interval, `scenario_finished`, `run_headless`). Tune the timings until the tests pass, changing
  timings only, never logic.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Run ruff, then commit `feat(simulation): add four scripted demo scenarios`.

### Task 4: Caption

**Files:**
- Create: `src/ambugreen/sim_caption.py`
- Test: `tests/simulation/test_caption.py`

**Interfaces:**
- Consumes: `World` (decider trackers, `uno.phase`, `uno.lane`, `scores`, vehicles) and `in_zone`
  from Task 2.
- Produces: `caption(world: World, now_s: float) -> str`.

  Each state maps to one template. The wording is the builder's call, but each caption must
  contain the substring shown. The states are checked in this order (first match wins), using a
  list of `(predicate, template)` pairs, not an if/elif chain:

  | State | Must contain |
  |---|---|
  | uno phase `PRIO_GREEN` | `"green for the ambulance"` |
  | `PRIO_CLEARING` | `"clearing lane"` |
  | `PRIO_ALL_RED` | `"all red"` |
  | `PRIO_EXIT_YELLOW` / `PRIO_EXIT_ALL_RED` | `"back to the normal cycle"` |
  | an ambulance in a zone whose tracker is cooling down | `"cool-down"`, plus seconds left |
  | an ambulance in a zone, not yet confirmed | `"sees an ambulance"`, plus the score as %, plus `"confirming n/3"` |
  | otherwise | `"Normal cycle"`, plus the green lane |

- [ ] **Step 1: Write the failing tests.** There is one test per row. Build the world with
  `make_world` and set the state directly on `uno`, the trackers and the vehicles, e.g.
  `test_caption_prio_green`.
- [ ] **Step 2:** Run the tests. Expected: FAIL on import.
- [ ] **Step 3:** Implement `caption`.
- [ ] **Step 4:** Run `uv run pytest tests/simulation -q`. Expected: all pass.
- [ ] **Step 5:** Run ruff, then commit `feat(simulation): narrate the crossing with a caption`.

### Task 5: Drawing (look A, better cars, panel, overlays)

**Files:**
- Create: `src/ambugreen/sim_draw.py`, holding all drawing moved out of `simulation.py`.
- Modify: `src/ambugreen/simulation.py`
- Test: `tests/simulation/test_draw.py` and `tests/simulation/conftest.py`. The conftest gets a
  `pygame_ready` fixture: `monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")`, then
  `pygame.init()`, yield, `pygame.quit()`.

**Interfaces:**
- Consumes: `World`, `Vehicle`, `KIND_LENGTH_PX`, `VEHICLE_WIDTH_PX` and the geometry constants
  (Task 2), `caption` (Task 4), `SimReport`.
- Produces:
  - **`View`:** a `@dataclass(slots=True)` with `font: pygame.font.Font`,
    `big_font: pygame.font.Font`, `thumbs: dict[Path, pygame.Surface]`,
    `sprites: dict[tuple, pygame.Surface]`, `frame: int`, `speed: float`,
    `scenario_name: str | None`, `help_visible: bool` and `end_card: SimReport | None`.
  - **`make_view() -> View`:** uses Segoe UI and falls back to `pygame.font.Font(None, size)` when
    the system font is missing.
  - **`draw_frame(surface: pygame.Surface, world: World, view: View, now_s: float) -> None`:**
    draws the scene, lights, vehicles, caption bar and panel, then the help overlay if
    `help_visible`, then the end card if `end_card` is set.
  - **`CarShape`:** a `@dataclass(frozen=True, slots=True)` describing one kind:
    - window spans
    - the roof span
    - `sign: bool` (the taxi's roof sign)
    - `cross: bool` and `light_bar: bool` (the ambulance)

    `CAR_SHAPES: dict[VehicleKind, CarShape]`. A single
    `paint_vehicle(kind: VehicleKind, colour: tuple[int, int, int], braking: bool, flash_on: bool) -> pygame.Surface`
    draws an upright sprite (nose up), cached in `view.sprites` by its arguments. Lane A blits it
    rotated −90° (nose east).
  - **Scene:**
    - grass, a building in each corner with an inset roof, a few trees
    - grey sidewalks with kerbs, and dashed centre markings
    - zebra crosswalks before each stop line, and the camera zone as a faint blue tint
    - a traffic-light housing with a soft halo around the lit lamp

    The ambulance gets a ring whose radius pulses with `view.frame`.
  - **Panel (light background):** for each lane, a 120 px camera thumbnail with a "● CAM" tag,
    "ambulance NN%" or "normal NN%", a score bar (red for ambulance, green for normal), the
    confirm state and the light. Below the lanes: the Pi → Uno line, the Uno phase, the scenario
    name or "Free play", the speed `×N`, the stats (ambulances, mean delay, false greens,
    hits/misses), and "H: help".
  - **Help overlay:** a dimmed scene with a card listing every key from the design table.
  - **End card:** shows ambulances served, mean delay, false greens and model hits/misses, plus
    "any key: continue, ESC: quit".

- [ ] **Step 1: Write the failing smoke tests.** They use the `pygame_ready` fixture and an
  offscreen `pygame.Surface((WORLD_PX + PANEL_PX, WORLD_PX))`.
  - `test_paint_vehicle_every_kind`: parametrized over `VehicleKind`. The sprite size is
    `(VEHICLE_WIDTH_PX + SHADOW_PX, KIND_LENGTH_PX[kind] + SHADOW_PX)`, with
    `sim_draw.SHADOW_PX = 4`.
  - `test_braking_changes_tail_lights`: the braking and non-braking sprites of one kind differ at
    the tail-light pixels.
  - `test_draw_frame_with_help_and_end_card`: draws a world after 60 headless steps with
    `help_visible=True` and an `end_card`, and does not raise.
- [ ] **Step 2:** Run the tests. Expected: FAIL on import.
- [ ] **Step 3:** Implement `sim_draw.py` and make `simulation.py` call `draw_frame`. GIF capture
  stays in `simulation.py`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Run ruff, then commit `feat(simulation): draw a city crossing with detailed cars`.

### Task 6: Orchestration, keys and entry point

**Files:**
- Modify: `src/ambugreen/simulation.py`
- Modify: `src/ambugreen/settings.py` (`SimulationSettings`)
- Modify: `config/ambugreen.yaml` (`simulation`)
- Test: `tests/simulation/test_controls.py` and the existing `tests/simulation/test_simulation.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - **New `SimulationSettings` fields:**
    - `speed_steps: list[FiniteFloat]`, YAML `[0.5, 1, 2, 4]`
    - `demo_duration_s: FiniteFloat`, YAML `3600`
    - `demo_ambulance_every_s: FiniteFloat`, YAML `30`
    - `demo_seed: int`, YAML `1`
  - **`SimConfig`:** gains `scenario: int | None = None` as its last field.
  - **`Controls`:** a `@dataclass(slots=True)` with `paused`, `step_once`, `speed_index` (starts
    at the index of `1`), `help_visible`, `end_card: SimReport | None` and `running`.
  - **`Demo`:** a `@dataclass(slots=True)` with `world`, `controls`, `config: SimConfig`,
    `scenario_key: int | None` and the images and scorer needed to rebuild the world.
  - **Key actions:** `KEY_ACTIONS: dict[int, Callable[[Demo], None]]` built with
    `functools.partial`. `+` maps to `K_PLUS`, `K_EQUALS` and `K_KP_PLUS`; `-` maps to `K_MINUS`
    and `K_KP_MINUS`. The actions are:

    | Action | Effect |
    |---|---|
    | `request_ambulance(demo, lane)` | send an ambulance down `lane` |
    | `start_scenario(demo, key)` | rebuild the world with `SCENARIOS[key]` |
    | `toggle_pause` | pause or resume |
    | `step_once` | only sets the flag when paused |
    | `change_speed(demo, delta)` | move through the speed steps, clamped |
    | `reset` | rebuild the world with the same `scenario_key` |
    | `toggle_help` | show or hide the help overlay |
    | `quit_demo` | quit |

    While the end card is showing, any key except ESC closes it and calls
    `start_scenario(demo, None)` (free play), and ESC quits.
  - **`ticks_due(speed: float, frame: int) -> int`:** returns `1 if frame % round(1 / speed) == 0 else 0`
    when `speed < 1`, otherwise `int(speed)`.
  - **`run_simulation`:** keeps its signature. The headless path is `run_headless` plus the
    optional GIF. The interactive path runs `ticks_due` steps per frame. It sets
    `controls.end_card = report(world)` when the duration is up or `scenario_finished`, and waits
    for a key.
  - **`main(argv: list[str] | None = None) -> None`:**
    - parses `--scenario {1,2,3,4}` with argparse
    - loads `TfliteClassifier(project_root() / model.tflite_path)` and the test split (Task 1)
    - scores with a `functools.cache`-wrapped method on a small `CachedScorer` class (no closure)
    - runs `SimConfig(demo_duration_s, False, None, demo_seed, demo_ambulance_every_s, scenario)`
    - ends with `if __name__ == "__main__": main()`

- [ ] **Step 1: Write the failing tests.** They are pure, with no display: build a `Demo` with
  `fake_scorer` and call the actions directly.
  - `test_ticks_due`: `[ticks_due(0.5, f) for f in range(4)] == [1, 0, 1, 0]`,
    `ticks_due(2, 7) == 2` and `ticks_due(4, 0) == 4`.
  - `test_speed_clamps`: 10 × `change_speed(+1)` gives speed `4`, and 10 × `change_speed(-1)`
    gives `0.5`.
  - `test_step_key_only_works_when_paused`: unpaused, `step_once` leaves `controls.step_once`
    `False`. Paused, it sets `True`.
  - `test_reset_rebuilds_world`: after a request and some steps, `reset` gives a new `World`
    object with `vehicles == []`, `ambulances == 0`, an empty `pending_ambulances` and a fresh
    `uno.phase is Phase.NORMAL_GREEN`.
  - `test_start_scenario_loads_scenario`: `start_scenario(demo, 3)` sets
    `demo.world.scenario is SCENARIOS[3]` and `demo.scenario_key == 3`.
  - `test_headless_scenario_via_run_simulation`:
    `run_simulation(SimConfig(120, True, None, 7, 20, scenario=1), ...)` reports `ambulances == 1`.
- [ ] **Step 2:** Run `uv run pytest tests/simulation -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement the settings, `Controls`, `Demo`, the actions, `ticks_due`, the
  `run_simulation` loop and `main`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Manual check.**
  1. Run `uv run python -m ambugreen.simulation --scenario 3`.
  2. Press every key once and confirm:
     - the caption follows the hand-over
     - `H` shows every key
     - the end card appears when the scenario finishes
  3. Take a screenshot for the user.
- [ ] **Step 6:** Run ruff, then commit
  `feat(simulation): add demo keys, speed control and a module entry point`.

### Task 7: Docs

**Files:**
- Modify: `README.md`
- Modify: `notebooks/ambugreen_mobilenet_simulation.ipynb`. Edit section 10's markdown cell
  source only; no code cell, no re-run.

- [ ] **Step 1:** In the README:
  - Update the Layout row for `src/ambugreen/` to list `split.py` and the `sim_*.py` modules.
  - Replace the interactive paragraph with
    `uv run python -m ambugreen.simulation [--scenario 1-4]` and the key table from the design.
  - Say that the cameras show test-split photos only.
- [ ] **Step 2:** In the notebook's section 10 markdown, replace the `K`/`L` key sentence with
  the new key list.
- [ ] **Step 3:** Run `uv run pytest -q` and
  `uv run python -c "import json; json.load(open('notebooks/ambugreen_mobilenet_simulation.ipynb', encoding='utf-8'))"`.
  Expected: all pass, and the JSON loads.
- [ ] **Step 4:** Commit `docs: document the simulation demo keys and scenarios`.
