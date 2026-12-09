import subprocess
import sys

from PIL import Image

from ambugreen.pi import PiLoop
from ambugreen.schema import Lane
from ambugreen.settings import get_settings

CALM, AMBULANCE = 0, 90  # red values; the fake classifier scores red / 100


class FakeCamera:
    """Shows a new picture on every call, unless repeating or lost."""

    def __init__(self, red: int | None) -> None:
        self.red = red  # None = lost
        self.repeated: Image.Image | None = None

    def latest(self, now_s: float, max_age_s: float) -> Image.Image | None:
        if self.repeated is not None:
            return self.repeated
        return None if self.red is None else Image.new("RGB", (2, 2), (self.red, 0, 0))


class FakeClassifier:
    version = "test"

    def score(self, image: Image.Image) -> float:
        return image.getpixel((0, 0))[0] / 100


class FakeLink:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def send(self, now_s: float, line: str) -> bool:
        self.lines.append(line)
        return True


class Rig:
    def __init__(self, red_a: int | None, red_b: int | None) -> None:
        self.cameras = {Lane.A: FakeCamera(red_a), Lane.B: FakeCamera(red_b)}
        self.link = FakeLink()
        self.loop = PiLoop(get_settings(), self.cameras, FakeClassifier(), self.link)

    def run(self, first_tick: int, last_tick: int) -> None:
        for tick in range(first_tick, last_tick + 1):
            self.loop.tick(tick / 10)


def test_confirmed_ambulance_is_sent() -> None:
    rig = Rig(CALM, AMBULANCE)
    rig.run(0, 5)
    assert rig.link.lines == ["HB v=test p=-\n", "HB v=test p=B\n"]


def test_tick_returns_the_priority() -> None:
    rig = Rig(CALM, AMBULANCE)
    assert [rig.loop.tick(t / 10) for t in range(3)] == [None, None, Lane.B]


def test_lost_camera_never_gets_priority() -> None:
    rig = Rig(None, CALM)
    rig.run(0, 20)
    assert all(line.endswith("p=-\n") for line in rig.link.lines)


def test_the_other_lane_works_while_a_camera_is_lost() -> None:
    rig = Rig(None, AMBULANCE)
    rig.run(0, 5)
    assert rig.link.lines[-1] == "HB v=test p=B\n"


def test_priority_drops_when_its_camera_is_lost() -> None:
    rig = Rig(CALM, AMBULANCE)
    rig.run(0, 5)
    rig.cameras[Lane.B].red = None
    rig.run(6, 10)
    assert rig.link.lines[-2:] == ["HB v=test p=B\n", "HB v=test p=-\n"]


def test_repeated_picture_counts_once() -> None:
    rig = Rig(CALM, AMBULANCE)
    rig.cameras[Lane.B].repeated = Image.new("RGB", (2, 2), (AMBULANCE, 0, 0))
    rig.run(0, 20)
    assert len(rig.link.lines) == 5
    assert all(line.endswith("p=-\n") for line in rig.link.lines)


def test_one_message_every_half_second() -> None:
    rig = Rig(CALM, CALM)
    rig.run(0, 49)
    assert len(rig.link.lines) == 10


def test_slow_scoring_sends_no_burst() -> None:
    rig = Rig(CALM, CALM)
    sent = []
    for now_s in (0.0, 1.8, 1.9, 2.0):
        rig.loop.tick(now_s)
        sent.append(len(rig.link.lines))
    assert sent == [1, 2, 2, 2]


def test_simulation_does_not_load_pi_libraries() -> None:
    code = "import sys, ambugreen.simulation; assert not {'cv2', 'serial'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
