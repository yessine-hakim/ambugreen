# Pi Program and Arduino Sketch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Raspberry Pi watches two cameras and tells the Arduino Uno which lane gets a green
light, and the Uno drives six LEDs.

**Architecture:** The Uno's rules are a C++ header translated from `uno.py`, compiled on the PC and
checked against it. On the Pi, one thread per camera keeps the newest picture, and a single loop
scores, decides and sends the message.

**Tech Stack:** Python 3.11–3.13, uv, OpenCV (headless), pyserial, pytest, ruff; Arduino C++,
arduino-cli, ziglang (tests only).

**Spec:** `docs/2026-12-09-pi-program-and-arduino-sketch-design.md`

## Global Constraints

- Work on branch `feat/pi-and-arduino`. Never push.
- Conventional Commits, subject at most 72 characters, no Claude attribution.
- uv only. Lint with `uv run ruff format src tests tests/simulation` and
  `uv run ruff check src tests tests/simulation`.
- Do not edit `sim_*.py`, `simulation.py`, `decision.py`, `classifier.py`, `protocol.py`, `uno.py`
  or any existing test, except to add tests to `tests/settings/test_settings.py`.
- `cv2` and `serial` are imported only by `camera.py`, `serial_link.py` and `pi.py`.
- `uv add` must not change the version of any package already in `uv.lock`.
- No nested functions, annotated return types, `FiniteFloat` for float settings. Durations use
  `time.monotonic()`.

## Review Focus

Each line is pinned by a test in the task named.

1. A message is garbled, too long or has a `\r`: the Uno ignores it or reads it as `protocol.py`
   would (Task 1).
2. A camera is missing, fails later or makes OpenCV raise: its lane is lost, and the reader keeps
   reconnecting (Task 3).
3. A camera stutters: one repeated picture never confirms an ambulance (Task 5).
4. The Uno is unplugged at start, or mid-run: the Pi program keeps running and reconnects (Task 4).
5. Scoring is slow: messages still go out on time, without a burst to catch up (Task 5).

---

### Task 1: The Uno's rules in C++

**Files:**
- Create: `arduino/ambugreen/traffic_rules.h`, `tests/arduino/rules_runner.cpp`,
  `tests/arduino/test_traffic_rules.py`
- Modify: `pyproject.toml`, `uv.lock`

**Interfaces:**
- Produces, in `traffic_rules.h` (needs only `<stdint.h>` and `<string.h>`):

```cpp
const uint32_t NORMAL_GREEN_MS = 8000;
const uint32_t YELLOW_MS = 3000;
const uint32_t ALL_RED_MS = 1000;
const uint32_t MAX_PRIORITY_MS = 30000;
const uint32_t HEARTBEAT_TIMEOUT_MS = 2000;
enum Light : uint8_t { RED, YELLOW, GREEN };

class LineReader {  // builds lines from serial bytes
 public:
  const char* push(char c);  // the finished line without its '\n', or nullptr
};

class TrafficRules {
 public:
  void begin(uint32_t nowMs);
  void onLine(uint32_t nowMs, const char* line);
  void update(uint32_t nowMs);
  Light light(uint8_t lane) const;  // 0 = A, 1 = B
};
```

- [ ] **Step 1: Add the compiler:** `uv add --dev ziglang`

- [ ] **Step 2: Write the runner** `rules_runner.cpp`. It calls `begin` with the first step's time.
  For each stdin line `<ms> <hex bytes>` (the hex may be empty), it pushes the bytes through
  `LineReader`, calls `onLine` for each finished line, calls `update`, and prints both lanes' lights as
  two letters, such as `GR`. Create the header with the declarations above and empty bodies, so it
  compiles.

- [ ] **Step 3: Write the failing tests** in `test_traffic_rules.py`:

```python
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ambugreen.schema import Lane
from ambugreen.settings import get_settings, project_root
from ambugreen.uno import UnoController

pytest.importorskip("ziglang")

SKETCH_DIR = project_root() / "arduino" / "ambugreen"
TICK_MS = 100
MAX_LINE = 63
REAL_LINES = ["HB v=t p=A\n", "HB v=t p=B\n", "HB v=t p=-\r\n", ""]
BAD_LINES = ["HB v=t p=?\n", "noise\n", "\n", "HB v=t p=A extra\n", "HB  v=t p=A\n", "HB v= p=A\n"]
LONG_LINE = "HB v=" + "x" * 80 + " p=A\n"

Steps = list[tuple[int, str]]


@pytest.fixture(scope="session")
def runner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    exe = tmp_path_factory.mktemp("rules") / "rules.exe"
    source = Path(__file__).with_name("rules_runner.cpp")
    command = [sys.executable, "-m", "ziglang", "c++", "-std=c++11", "-Wall", "-Werror"]
    subprocess.run([*command, f"-I{SKETCH_DIR}", "-o", str(exe), str(source)], check=True)
    return exe


def cpp_lights(runner: Path, steps: Steps, offset_ms: int = 0) -> list[str]:
    feed = "".join(f"{(ms + offset_ms) % 2**32} {raw.encode().hex()}\n" for ms, raw in steps)
    return subprocess.run([runner], input=feed, capture_output=True, text=True, check=True).stdout.split()


def python_lights(steps: Steps) -> list[str]:
    uno, result = UnoController(get_settings().uno), []
    for ms, raw in steps:
        if raw and len(raw.rstrip("\r\n")) <= MAX_LINE:
            uno.on_line(ms / 1000, raw)
        uno.update(ms / 1000)
        result.append("".join(uno.lights[lane][0] for lane in Lane))
    return result


def random_steps(seed: int) -> Steps:
    """Three minutes of messages every 0.5 s, with changes, silences and bad lines."""
    rng, steps = random.Random(seed), []
    while len(steps) < 1800:
        pool = REAL_LINES if rng.random() < 0.8 else [*BAD_LINES, LONG_LINE]
        line = rng.choice(pool)
        for _ in range(rng.choice([1, 7, 25, 60, 400])):
            ms = len(steps) * TICK_MS
            steps.append((ms, line if ms % 500 == 0 else ""))
    return steps


@pytest.mark.parametrize("seed", range(20))
def test_sketch_matches_uno_py(runner: Path, seed: int) -> None:
    steps = random_steps(seed)
    assert cpp_lights(runner, steps) == python_lights(steps)


def test_clock_rollover_changes_nothing(runner: Path) -> None:
    steps = random_steps(1)
    assert cpp_lights(runner, steps, offset_ms=2**32 - 60_000) == python_lights(steps)


def test_line_split_across_reads(runner: Path) -> None:
    steps = [(0, "HB v=t"), (100, " p=B\n"), (200, "")]
    assert cpp_lights(runner, steps)[-1] == "YR"  # lane A clears for B


@pytest.mark.parametrize("raw", [*BAD_LINES, LONG_LINE])
def test_bad_line_is_ignored(runner: Path, raw: str) -> None:
    assert cpp_lights(runner, [(0, ""), (100, raw.replace("p=A", "p=B"))])[-1] == "GR"


def test_timings_match_the_settings() -> None:
    header = (SKETCH_DIR / "traffic_rules.h").read_text()
    for name, seconds in get_settings().uno.model_dump().items():
        constant = name.upper().removesuffix("_S") + "_MS"
        found = re.search(rf"{constant} = (\d+);", header)
        assert found is not None and int(found[1]) == seconds * 1000, name
```

- [ ] **Step 4: Run them:** `uv run pytest tests/arduino -q`. Expected: the comparison tests FAIL on
  different lights. The first compile can take a few minutes.

- [ ] **Step 5: Implement the header.** Translate `uno.py` state for state, keeping the order in
  `update`: heartbeat timeout, drop, grant, timer. Three things differ from Python:
  - Compare times as `nowMs - startedMs >= duration`, unsigned, with no tolerance.
  - Keep a "heard" flag, false at start and after a timeout, instead of minus infinity. It stops an
    old heartbeat looking recent after the clock rolls over.
  - `onLine` accepts exactly `HB v=<1+ non-space chars> p=<A|B|->`, with an optional final `\r`.
    `LineReader` drops any line over 63 characters, up to its `\n`.

- [ ] **Step 6: Run everything:** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 7: Lint and commit:** `feat(arduino): add the traffic rules in c++`

---

### Task 2: The Arduino sketch

**Files:**
- Create: `arduino/ambugreen/ambugreen.ino`
- Modify: `README.md` (new section "Arduino Uno")

**Interfaces:**
- Consumes: `LineReader`, `TrafficRules` and `Light` from Task 1.
- Produces: a sketch reading messages at 115200 baud.

- [ ] **Step 1: Write the sketch.** Pins are `{2, 3, 4}` for lane A and `{5, 6, 7}` for lane B, in
  red, yellow, green order. `setup` sets the pins as outputs, lights both reds, starts `Serial` at
  115200, waits 1 s and calls `begin(millis())`. Each `loop` pushes every available byte, passes
  finished lines to `onLine`, calls `update`, and writes all six pins.

- [ ] **Step 2: Compile it for the Uno** (this does not upload):

```powershell
& "C:\Program Files\Arduino CLI\arduino-cli.exe" compile --fqbn arduino:avr:uno arduino/ambugreen
```

Expected: success, reporting the program's size, with no warning from our files.

- [ ] **Step 3: Write the README section:** the wiring table, one 220 Ω resistor per LED and a
  common ground, the Uno's own 9 V adapter and why it is needed, how to upload from the Arduino IDE, and that a board without the Pi must run the
  normal cycle. Add the message test, which works from a PC with `COM3` as the port:

```bash
uv run python -c "import serial, time; s = serial.Serial('/dev/ttyACM0', 115200); time.sleep(3); [(s.write(b'HB v=test p=B\n'), time.sleep(0.5)) for _ in range(40)]"
```

Expected: lane B turns green and stays green for about 20 s, then the normal cycle returns.

- [ ] **Step 4: Commit:** `feat(arduino): add the uno sketch`

---

### Task 3: Cameras

**Files:**
- Create: `src/ambugreen/camera.py`, `tests/pi/test_camera.py`
- Modify: `src/ambugreen/settings.py`, `config/ambugreen.yaml`, `pyproject.toml`, `uv.lock`
- Test: also `tests/settings/test_settings.py`

**Interfaces:**
- Produces:
  - `PiSettings.camera_a: int | str` (`0`), `camera_b: int | str` (`2`),
    `frame_max_age_s: FiniteFloat` (`1`), `reconnect_s: FiniteFloat` (`1`).
  - `open_capture(source: int | str) -> cv2.VideoCapture`
  - `Camera(source: int | str, reconnect_s: float, opener: Callable[[int | str], cv2.VideoCapture] = open_capture)`
    with `start() -> None`, `stop() -> None` and
    `latest(now_s: float, max_age_s: float) -> Image.Image | None`. `now_s` is `time.monotonic()`.
    Until a new picture arrives, `latest` returns the same `Image` object.

- [ ] **Step 1: Add OpenCV:** `uv add opencv-python-headless`

- [ ] **Step 2: Write the failing tests.** In `test_settings.py`, check that the YAML's camera
  defaults load, and that a stream address loads as `str`. In `test_camera.py`, use a fake capture
  with `isOpened`, `read` and `release` that plays a list of results:

| Test | Asserts |
|---|---|
| `test_no_picture_before_the_first_frame` | `latest(...)` is `None` |
| `test_picture_is_rgb` | a frame of BGR `(255, 0, 0)` gives an image with pixel `(0, 0, 255)` |
| `test_old_picture_counts_as_lost` | with `max_age_s=1`, `latest` returns the picture at `time.monotonic()` and `None` at `time.monotonic() + 1.1` |
| `test_reconnects_after_a_failed_read` | first capture: one frame then failure; second: a new frame. `latest` returns the second, and the first was released |
| `test_missing_camera_keeps_trying` | `isOpened` is false twice, then true with a frame. The frame arrives |
| `test_opencv_error_does_not_kill_the_reader` | the first `read` raises `cv2.error`; the next capture's frame arrives |

After its list of results ends, the fake capture's `read` returns `(False, None)`. Wait for threads by polling up to 2 s with `reconnect_s=0.01`, and call `stop()` in every test.

- [ ] **Step 3: Run them:** `uv run pytest tests/pi tests/settings -q`. Expected: FAIL, no module
  `ambugreen.camera`.

- [ ] **Step 4: Implement.** The reader is a daemon thread: open, read until a read fails, release,
  wait `reconnect_s`, repeat. Log each loss and reconnection once. `open_capture` sets MJPG at 640x480
  for an `int` source. For a `str`, it uses `cv2.CAP_FFMPEG` with 5 s open and read timeouts.

- [ ] **Step 5: Run everything:** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 6: Lint and commit:** `feat(pi): read the two cameras`

---

### Task 4: The serial link

**Files:**
- Create: `src/ambugreen/serial_link.py`, `tests/pi/test_serial_link.py`
- Modify: `src/ambugreen/settings.py`, `config/ambugreen.yaml`, `pyproject.toml`, `uv.lock`

**Interfaces:**
- Produces:
  - `PiSettings.serial_port: str` (`/dev/ttyACM0`), `serial_baud: PositiveInt` (`115200`).
  - `SerialLink(port: str, baud: int, reconnect_s: float, opener: Callable[..., serial.Serial] = serial.Serial)`
    with `send(now_s: float, line: str) -> bool`, which returns whether the line was written. The port
    opens on the first `send`.

- [ ] **Step 1: Add pyserial:** `uv add pyserial`

- [ ] **Step 2: Write the failing tests** with a fake port:

| Test | Asserts |
|---|---|
| `test_sends_the_line` | `send` returns `True`, and the port received `b"HB v=t p=A\n"` |
| `test_missing_port_does_not_crash` | the opener raises `SerialException`: `send` returns `False` |
| `test_waits_before_reopening` | with `reconnect_s=1`, a send 0.5 s after a failed open does not try again, and one at 1.0 s does |
| `test_reopens_after_a_write_error` | `write` raises: `send` returns `False` and closes the port; a send 1 s later succeeds on a new port |
| `test_write_has_a_timeout` | the opener received `write_timeout=0.2` |

- [ ] **Step 3: Run them:** `uv run pytest tests/pi -q`. Expected: FAIL, no module
  `ambugreen.serial_link`.

- [ ] **Step 4: Implement.** Catch `OSError`, which covers every pyserial error. Log each loss and
  reconnection once.

- [ ] **Step 5: Run everything:** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 6: Lint and commit:** `feat(pi): send messages to the arduino`

---

### Task 5: The main loop and installation

**Files:**
- Create: `src/ambugreen/pi.py`, `tests/pi/test_pi.py`, `deploy/ambugreen.service`
- Modify: `README.md` ("Raspberry Pi 4", "Repository layout")

**Interfaces:**
- Consumes: `Camera` (Task 3), `SerialLink` (Task 4), and the existing `TfliteClassifier`,
  `PriorityDecider` and `encode_message`.
- Produces: `PiLoop(settings: Settings, cameras: dict[Lane, Camera], classifier: TfliteClassifier, link: SerialLink)`
  with `tick(now_s: float) -> Lane | None`, and `main() -> None`.

- [ ] **Step 1: Write the failing tests** with fake cameras, classifier and link. The fake cameras return
  a new `Image` on every call, unless the row says otherwise:

| Test | Asserts |
|---|---|
| `test_confirmed_ambulance_is_sent` | lane B's picture scores 0.9, A's 0.0. After ticks from 0.0 to 0.5 s, the last line sent is `HB v=test p=B\n` |
| `test_lost_camera_never_gets_priority` | A's camera gives `None` and B's scores 0.0: after 2 s, every line ends in `p=-` |
| `test_priority_drops_when_its_camera_is_lost` | B is confirmed, then its camera gives `None`: the next line ends in `p=-` |
| `test_repeated_picture_counts_once` | A's pictures keep changing and score 0.0, and B returns one picture scoring 0.9 on every call. After 2 s, every line ends in `p=-` |
| `test_one_message_every_half_second` | ticks every 0.1 s for 5 s (50 ticks) send 10 lines |
| `test_slow_scoring_sends_no_burst` | ticks at 0, 1.8, 1.9 and 2.0 s send exactly 2 lines, at 0 and 1.8 |
| `test_simulation_does_not_load_pi_libraries` | in a subprocess, importing `ambugreen.simulation` leaves `cv2` and `serial` out of `sys.modules` |

- [ ] **Step 2: Run them:** `uv run pytest tests/pi -q`. Expected: FAIL, no module `ambugreen.pi`
  (the last test passes already; it guards a constraint).

- [ ] **Step 3: Implement.** `tick` follows the spec's three steps, comparing pictures with `is`, and returns
  the current priority. After a message, the next one is
  due 0.5 s after the previous due time, or 0.5 s from now if that has already passed. Allow a 1e-6 s
  tolerance. `main` builds everything from the settings, starts the cameras, and ticks at `pi.fps`.
  It logs each priority change, and every 10 s the measured loop rate and both scores.

- [ ] **Step 4: Write `deploy/ambugreen.service`:** user `pi`, working directory
  `/home/pi/ambugreen`, command `.venv/bin/python -m ambugreen.pi` by absolute path, `Restart=always`,
  `RestartSec=1`, `StartLimitIntervalSec=0`, started by `multi-user.target`.

- [ ] **Step 5: Write the README parts:**
  - Install: clone, `uv sync --no-dev`, add the user to the `dialout` and `video` groups, set the
    cameras and port in the YAML, install and enable the service, and read its log with `journalctl`.
    Say to edit the service file when the user isn't `pi`.
  - The spec's five-point hardware checklist, with the expected result of each point.

- [ ] **Step 6: Run everything:** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 7: Check the simulation is unchanged:**

```powershell
uv run python -c "from ambugreen.simulation import *; s = get_settings(); r = project_root(); sc = CachedScorer(TfliteClassifier(r / s.model.tflite_path)); t = load_test_split(r / s.data.dataset_dir, 42, 20, 3); [print(run_simulation(SimConfig(d, True, None, seed, every), sc, t.ambulance, t.normal)) for d, seed, every in ((60, 42, 20), (3600, 1, 30))]"
```

Expected: 3 of 3 served with a 0.4 s mean, then 116 of 120 with about 1.35 s.
`git diff --stat main` lists none of the protected files.

- [ ] **Step 8: Lint and commit:** `feat(pi): add the main loop and boot service`

---

## Not verified by this plan

The hardware checklist needs the real Pi, Uno and cameras, so the user runs it. Until then, the model's
speed on the Pi, the wiring and the cameras are untested.
