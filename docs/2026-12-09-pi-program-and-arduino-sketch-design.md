# Pi program and Arduino sketch: design

Date: 2026-12-09. Status: approved, then amended while planning (Uno power supply, repeated pictures).

## Intent

On the real maquette, a toy ambulance on either lane gets a green light with no PC involved. The
`ambugreen` package already scores pictures, decides and writes the message. Two programs are
missing: one on the Raspberry Pi 4 that feeds the package with camera pictures and talks to the
Arduino, and one on the Arduino Uno that drives the six LEDs.

The wider rules come from `2026-11-27-ambulance-vision-model-design.md` and do not change.

## Success criteria

1. With the maquette wired, an ambulance on either lane gets its priority green.
2. Any single failure (camera, USB cable, Pi program) leaves the lights on a safe cycle.
3. Going from USB webcams to phones changes settings only, never code.
4. The simulation behaves exactly as before (see "The simulation must not change").

## Assumptions

- The Pi runs 64-bit Raspberry Pi OS and is connected to the Uno by USB.
- The Uno has its own 9 V adapter. Powered only by the Pi's USB cable, it would go dark when that cable
  or the Pi fails, instead of returning to the normal cycle.
- Each LED has its own Arduino pin and a 220 Ω resistor, and lights when the pin is HIGH.
- The cameras are not chosen yet. The design supports USB webcams and phone video streams.

## The Pi program

Command: `uv run python -m ambugreen.pi`

| Unit | Job |
|---|---|
| `src/ambugreen/camera.py` | One background reader thread per camera. Keeps only the newest picture, converted from OpenCV's BGR to RGB, with its arrival time. Reconnects by itself |
| `src/ambugreen/serial_link.py` | Sends one line to the Uno. Reopens the port after an error, without stopping the program |
| `src/ambugreen/pi.py` | The main loop and entry point |

The main loop runs at `pi.fps` (10 Hz):

1. Take each lane's newest picture. With none yet, or one older than `frame_max_age_s`, the lane's
   score is `None`, which the decider already treats as a lost camera.
2. Score the pictures with `TfliteClassifier` and pass the scores to `PriorityDecider`. If either lane
   still shows the picture from the last decision, skip this step until a new one arrives or the lane
   counts as lost. Otherwise one misread picture from a stuttering camera would count as the three
   needed to confirm an ambulance.
3. Every `heartbeat_period_s` (0.5 s), send `encode_message(...)` with the model's version.

Only the main loop sends the message. If it hangs or crashes, the messages stop and the Uno falls
back. Sending must not block: a serial write times out and counts as a lost link.

New settings under `pi` in `config/ambugreen.yaml`:

| Setting | Default | Meaning |
|---|---|---|
| `camera_a`, `camera_b` | `0`, `2` | webcam number, webcam path under `/dev/` (one USB socket, so the lanes cannot swap), or a phone's stream address |
| `serial_port` | `/dev/ttyACM0` | the Uno; clone boards are often `/dev/ttyUSB0` |
| `serial_baud` | `115200` | must match the sketch |
| `frame_max_age_s` | `1` | older than this, a camera counts as lost |
| `reconnect_s` | `1` | wait between attempts to reopen a camera or the port |

USB webcams are opened at 640x480 in MJPG, because two uncompressed streams can exceed what one USB
bus carries.

A systemd service file starts the program at boot and restarts it after a crash. The README explains
how to install it.

New dependencies: `opencv-python-headless` and `pyserial`.

## The Arduino sketch

| File | Job |
|---|---|
| `arduino/ambugreen/traffic_rules.h` | C++ translation of `uno.py` and of the message check in `protocol.py`. No Arduino calls, so it also compiles on a PC |
| `arduino/ambugreen/ambugreen.ino` | Reads USB lines and sets the LED pins |

| | Red | Yellow | Green |
|---|---|---|---|
| Lane A | 2 | 3 | 4 |
| Lane B | 5 | 6 | 7 |

- **Start:** both lanes are red for 1 s, then the cycle starts as in `uno.py`. Opening the USB port
  resets the Uno, so this also happens each time the Pi program connects.
- **Time:** milliseconds, with unsigned subtraction so the clock's rollover is harmless.
- **Messages:** a line longer than 63 characters is dropped up to its end. A line that `protocol.py`
  would reject is ignored and does not count as a heartbeat.
- **Timings:** copied from the `uno` section of the YAML. A test fails if the two differ.

## When something fails

| Problem | Result |
|---|---|
| A camera freezes or unplugs | Decisions pause for up to 1 s, then its lane cannot get priority and the other lane works. The reader keeps reconnecting |
| The USB cable to the Uno unplugs | After 2 s the Uno returns to the normal cycle. The Pi keeps reconnecting |
| The Pi program crashes or hangs | After 2 s the Uno returns to the normal cycle. systemd restarts a crash; a hang needs a manual restart |
| The message is garbled | The Uno ignores it |
| A setting or the model file is missing | The program stops with a clear error at start |

## The simulation must not change

- No `sim_*.py` file, `simulation.py`, `decision.py`, `classifier.py`, `protocol.py` or `uno.py` is
  edited. `settings.py` and the YAML only gain fields.
- OpenCV and pyserial are imported only by the Pi program, never by the simulation.
- The 89 existing tests pass unedited.
- The reference runs give the same numbers before and after: 60 s at seed 42 gives 3 of 3
  ambulances, and one hour at seed 1 gives 116 of 120 with a 1.35 s mean wait.

## Testing

**Automatic, on a PC, with no hardware:**

- Pi program: fake cameras and a fake serial port. Covers a confirmed ambulance, a stale picture, a
  camera that reconnects, a port that fails and comes back, and the heartbeat period.
- Arduino rules: the C++ is compiled on the PC and run beside `uno.py` on the same random message
  sequences, with silences and garbled lines. The lights must be identical at every step. The team PC has
  no C++ compiler, so `ziglang` joins the dev dependencies. The Pi skips it with `uv sync --no-dev`.

**Manual checklist with the hardware, in the README:**

1. Arduino and LEDs alone: the normal cycle runs.
2. Pi and Arduino: the lights respond to messages.
3. Cameras: each lane sees its own side, and the ambulance is recognized.
4. Speed: the loop's measured rate on the Pi. Below 10 Hz, confirming an ambulance takes longer.
5. Failures: unplug each camera and the Arduino cable, and stop the program.

## Out of scope

- Retraining, and a tool for taking training photos.
- Detecting video lag: a phone stream that arrives late but steadily looks fresh to the Pi.
- The existing rule where the other lane can flash green for an instant when the Pi's signal drops
  and returns during a priority. The sketch copies `uno.py` exactly.
