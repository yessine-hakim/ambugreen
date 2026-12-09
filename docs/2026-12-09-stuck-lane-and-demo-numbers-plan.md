# Stuck Lane and Demo Numbers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A camera stuck on "ambulance" can no longer block the other lane, and the simulation
reports how many ambulances got priority and how long they waited for a green light.

**Architecture:** `PriorityDecider` (Pi side) gives up on a lane that has held priority for 30 s.
The simulation measures service from the Uno's priority green instead of the Pi's message. The Uno
state machine does not change.

**Tech Stack:** Python 3.11–3.13, uv, pydantic-settings + YAML, Pygame, pytest, ruff.

**Spec:** the two problems below, plus `docs/2026-11-27-ambulance-vision-model-design.md`
("Decision logic on the Pi") and `docs/2026-12-08-simulation-demo-design.md`.

1. **Stuck lane.** The first confirmed lane keeps priority until its score drops. If camera A wrongly
   sees an ambulance forever, the Pi always sends `p=A`. The Uno caps A's green at 30 s, but B's
   ambulance is never requested.
2. **Misleading numbers.** The report doesn't show ambulances that never got priority (4 of 120 in
   an hour of free play). "Mean delay" ends at the Pi's message, up to 4 s before the green.

## Global Constraints

- Work on branch `fix/stuck-lane-and-demo-numbers`. Never push.
- Conventional Commits, subject at most 72 characters, no Claude attribution.
- uv only. Lint with `uv run ruff format src tests tests/simulation` and
  `uv run ruff check src tests tests/simulation`: pyproject's exclude hides `tests/simulation`.
- No new dependencies, no nested functions, annotated return types.
- Tunable values live in `config/ambugreen.yaml` and `settings.py`, with `FiniteFloat` for floats.
- The notebook's code cells keep working unedited. Do not re-run the notebook: it retrains the model.

## Review Focus

Each line is pinned by a test in the task named.

1. The other lane was already confirmed while waiting: it still gets its own full 30 s (Task 1).
2. Both cameras are stuck: no lane is requested, so the normal cycle runs (Task 1).
3. A stuck camera recovers: after its normal release and cool-down it can request again (Task 1).
4. No ambulance gets priority: the report says so, with no delay and no crash (Task 2).
5. A missed ambulance drives through on an ordinary green: it does not count as served (Task 2).

---

### Task 1: The Pi gives up on a lane after 30 s

**Files:**
- Modify: `src/ambugreen/decision.py` (`PriorityDecider`), `src/ambugreen/settings.py`
  (`DecisionSettings`), `config/ambugreen.yaml`
- Modify: `README.md` ("How it works", step 3), `docs/2026-11-27-ambulance-vision-model-design.md`
  ("Decision logic on the Pi", rule 4)
- Test: `tests/decision/test_decision.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `DecisionSettings.max_request_s: FiniteFloat` (`30` in the YAML, under `decision`).
  `PriorityDecider.update(now_s, scores) -> Lane | None` keeps its signature.

- [ ] **Step 1: Create the branch:** `git switch -c fix/stuck-lane-and-demo-numbers`

- [ ] **Step 2: Write the failing tests** in `tests/decision/test_decision.py`, using its `Feed`:

```python
def test_stuck_lane_yields_and_waiting_lane_gets_a_full_turn() -> None:
    feed = Feed()
    feed.run(0.3, 0.9)  # A takes priority at t = 0.2
    assert feed.run(29.9, 0.9, 0.9) is Lane.A
    assert feed.step(0.9, 0.9) is Lane.B  # t = 30.2
    assert feed.run(29.9, 0.9, 0.9) is Lane.B
    assert feed.step(0.9, 0.9) is None  # both stuck: normal cycle


def test_stuck_lane_can_request_again_after_it_recovers() -> None:
    feed = Feed()
    feed.run(0.3, 0.9)
    assert feed.run(30.0, 0.9) is None
    assert feed.run(5.0, 0.9) is None  # still stuck: not requested again
    feed.run(3.1, 0.1)  # released on the last frame
    assert feed.run(9.9, 0.9) is None  # cool-down
    assert feed.run(0.5, 0.9) is Lane.A


def test_stuck_lane_does_not_keep_the_other_lane_from_its_green() -> None:
    feed = Feed()
    uno = UnoController(get_settings().uno)
    b_green_at: float | None = None
    while feed.now < 40 and b_green_at is None:
        now, send = feed.now, feed.frame % 5 == 0
        lane = feed.step(0.9, 0.9 if now >= 10 else 0.0)
        if send:
            uno.on_line(now, encode_message(PiMessage("test", lane)))
        uno.update(now)
        if uno.phase is Phase.PRIO_GREEN and uno.lane is Lane.B:
            b_green_at = now
    assert b_green_at == pytest.approx(34.6)
```

New imports: `pytest`, `encode_message`, `PiMessage`, `Phase`, `UnoController`.

- [ ] **Step 3: Run them:** `uv run pytest tests/decision -q`. Expected: the 3 new tests FAIL (A
  keeps priority), the existing ones pass.

- [ ] **Step 4: Implement.** Add `max_request_s` to `DecisionSettings` and the YAML. In
  `PriorityDecider`, add `active_since: float` and `exhausted: set[Lane]`, and make each `update`:

  1. Update **both** trackers, and collect the confirmed lanes.
  2. Remove from `exhausted` every lane that is no longer confirmed.
  3. If the active lane has been active for `max_request_s` (minus `TIME_EPS_S`), add it to `exhausted`.
  4. The requesting lanes are the confirmed ones not in `exhausted`.
  5. Pick the active lane as today. When it changes, set `active_since = now_s`. Do not use
     `confirmed_at`: a waiting lane would lose its turn.

- [ ] **Step 5: Run everything:** `uv run pytest -q`. Expected: 82 passed.

- [ ] **Step 6: Update the docs.** Both passages must say that a lane holding priority for 30 s is
  given up, and cannot request again until its score has dropped and it has been released.

- [ ] **Step 7: Lint and commit** the files above:
  `fix(decision): give up on a lane that holds priority for 30 s`

---

### Task 2: Report ambulances served and the wait for green

**Files:**
- Modify: `src/ambugreen/sim_world.py` (`SimReport`, `record_line_metrics`, `step`, `report`)
- Modify: `src/ambugreen/sim_draw.py` (`stat_lines`, `draw_end_card`)
- Modify: `README.md:50`, `docs/2026-12-08-simulation-demo-design.md` (end card list)
- Test: `tests/simulation/test_scenarios.py`, `test_simulation.py`, `test_draw.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `SimReport.served: int = 0`, as its **last** field because tests build it positionally.
  `record_priority_green(world: World, now_s: float) -> None` in `sim_world.py`.

- [ ] **Step 1: Write the failing tests.**

In `test_scenarios.py`, add `assert result.served == len(scenario.ambulances)` to
`test_every_scenario_serves_its_ambulances`, and add:

```python
def test_delay_runs_until_the_priority_green(images: Images, fake_scorer: Scorer) -> None:
    result = run_headless(scenario_world(images, fake_scorer, SCENARIOS[3]), 30.0)
    assert result.mean_delay_s is not None and result.mean_delay_s >= 4.0  # yellow 3 s + all red 1 s


def score_nothing(path: Path) -> float:
    return 0.05


@pytest.mark.parametrize("key", [1, 2, 3, 4])
def test_missed_ambulances_are_not_served(images: Images, key: int) -> None:
    scenario = SCENARIOS[key]  # in scenario 1 the ambulance drives through on an ordinary green
    result = run_headless(scenario_world(images, score_nothing, scenario), scenario.duration_s)
    assert result.ambulances == len(scenario.ambulances)
    assert result.served == 0
    assert result.mean_delay_s is None
```

In `test_simulation.py`, replace the last assertion, since the delay now includes the light change:

```python
    assert report.served == report.ambulances
    assert report.mean_delay_s is not None and report.mean_delay_s < 5.0
```

In `test_draw.py`:

```python
def test_panel_shows_ambulances_served_and_wait_for_green(
    images: tuple[list[Path], list[Path]], fake_scorer: Callable[[Path], float]
) -> None:
    world = make_world(fake_scorer, images[0], images[1], seed=3, ambulance_every_s=1e9)
    world.ambulances, world.delays = 2, [4.2]
    lines = stat_lines(world, make_view())
    assert "Ambulances given priority: 1 of 2" in lines
    assert "Mean wait for green: 4.2 s" in lines
```

- [ ] **Step 2: Run them:** `uv run pytest tests/simulation -q`. Expected: FAIL (`SimReport` has no
  `served`, the delay is 0.2 s, the panel text differs).

- [ ] **Step 3: Implement the measurement** in `sim_world.py`.

  - `record_line_metrics` keeps only the false-green count and `last_sent`.
  - `record_priority_green` runs every tick, at the end of `step`, after `world.uno.update(now_s)`.
    When the Uno's phase is `Phase.PRIO_GREEN`, every vehicle on `world.uno.lane` with `entered_s`
    set, no `delay_s` and `s < clear_s` gets `delay_s = now_s - entered_s`, appended to `world.delays`.
  - `report` sets `served=len(world.delays)`. Update the `mean_delay_s` comment: camera-zone entry to
    priority green, over served ambulances only.

- [ ] **Step 4: Implement the display** in `sim_draw.py`. In both the panel and the end card, replace
  the "Ambulances seen" and "Mean delay" lines, keeping the line count:

  - `Ambulances given priority: {served} of {ambulances}`
  - `Mean wait for green: {delay}`, still `-` when none was served

- [ ] **Step 5: Run everything:** `uv run pytest -q`. Expected: 88 passed.

- [ ] **Step 6: Check the real model.** Run from the repo root:

```powershell
uv run python -c "from ambugreen.simulation import *; s = get_settings(); r = project_root(); sc = CachedScorer(TfliteClassifier(r / s.model.tflite_path)); t = load_test_split(r / s.data.dataset_dir, 42, 20, 3); [print(run_simulation(SimConfig(d, True, None, seed, every), sc, t.ambulance, t.normal)) for d, seed, every in ((60, 42, 20), (3600, 1, 30))]"
```

Expected: 3 ambulances, 3 served and a 0.4 s mean for the 60 s run; 120 ambulances, 116 served and
about 1.35 s for the hour.

- [ ] **Step 7: Update the docs.** README line 50 becomes: "Headless simulation: 116 of 120
  ambulances given priority in an hour, 0 false greens, 1.3 s mean wait for green." The design doc's
  end card list gets the two new lines.

- [ ] **Step 8: Look at it.** Run `uv run python -m ambugreen.simulation --scenario 4`. Expected: the
  end card reads "1 of 2", and no panel text is cut off or overlaps the scenario keys.

- [ ] **Step 9: Lint and commit** the files above:
  `fix(simulation): report ambulances served and the wait for green`

---

## Out of scope

- Retraining, the near-duplicate photos in the test split, and LiteRT on Windows.
- Scenario 4's missed photo: the new report shows the miss but does not change the photo.
- The `SimReport` saved in the notebook's output, which stays old until the notebook is next run.
