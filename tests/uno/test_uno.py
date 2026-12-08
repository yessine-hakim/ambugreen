from ambugreen.schema import Lane, Light
from ambugreen.settings import get_settings
from ambugreen.uno import UnoController

FRAME_S = 0.1
HB_EVERY_FRAMES = 5  # the Pi sends a line every 0.5 s

G, Y, R = Light.GREEN, Light.YELLOW, Light.RED


class Rig:
    """Drives an UnoController at 10 Hz and records the lights of every frame."""

    def __init__(self) -> None:
        self.uno = UnoController(get_settings().uno)
        self.frame = 0
        self.history: dict[int, tuple[Light, Light]] = {}

    def run_until(self, until_s: float, line: str | None = None) -> None:
        while self.frame < round(until_s / FRAME_S):
            now = self.frame * FRAME_S
            if line is not None and self.frame % HB_EVERY_FRAMES == 0:
                self.uno.on_line(now, line)
            self.uno.update(now)
            lights = self.uno.lights
            self.history[self.frame] = (lights[Lane.A], lights[Lane.B])
            self.frame += 1

    def at(self, t_s: float) -> tuple[Light, Light]:
        return self.history[round(t_s / FRAME_S)]


def test_normal_cycle() -> None:
    rig = Rig()
    rig.run_until(26.0)
    assert rig.at(0.0) == rig.at(7.9) == (G, R)
    assert rig.at(8.0) == rig.at(10.9) == (Y, R)
    assert rig.at(11.0) == rig.at(11.9) == (R, R)
    assert rig.at(12.0) == rig.at(19.9) == (R, G)
    assert rig.at(20.0) == rig.at(22.9) == (R, Y)
    assert rig.at(23.0) == (R, R)
    assert rig.at(24.0) == rig.at(25.9) == (G, R)


def test_priority_sequence_from_other_green() -> None:
    rig = Rig()
    rig.run_until(2.0)
    rig.run_until(8.0, "HB v=t p=B\n")
    assert rig.at(1.9) == (G, R)
    assert rig.at(2.0) == rig.at(4.9) == (Y, R)
    assert rig.at(5.0) == rig.at(5.9) == (R, R)
    assert rig.at(6.0) == rig.at(7.9) == (R, G)


def test_priority_held_then_released_through_yellow() -> None:
    rig = Rig()
    rig.run_until(20.0, "HB v=t p=B\n")
    rig.run_until(26.0, "HB v=t p=-\n")
    assert rig.at(4.0) == rig.at(19.9) == (R, G)
    assert rig.at(20.0) == rig.at(22.9) == (R, Y)
    assert rig.at(23.0) == (R, R)
    assert rig.at(24.0) == rig.at(25.9) == (G, R)


def test_cap_at_30s_and_no_regrant_until_request_drops() -> None:
    rig = Rig()
    rig.run_until(40.0, "HB v=t p=B\n")
    assert rig.at(33.9) == (R, G)
    assert rig.at(34.0) == (R, Y)
    assert all(rig.at(t / 10)[1] != G for t in range(340, 400))
    rig.run_until(40.5, "HB v=t p=-\n")
    rig.run_until(46.0, "HB v=t p=B\n")
    assert rig.at(45.0) == (R, G)


def test_heartbeat_loss_returns_to_normal() -> None:
    rig = Rig()
    rig.run_until(10.1, "HB v=t p=B\n")  # last line at 10.0 s
    rig.run_until(13.0)
    assert rig.at(11.9) == (R, G)
    assert rig.at(12.0) == (R, Y)


def test_garbage_line_is_not_a_heartbeat() -> None:
    rig = Rig()
    rig.run_until(10.1, "HB v=t p=B\n")
    rig.run_until(13.0, "HB v=t p=?\n")
    assert rig.at(11.9) == (R, G)
    assert rig.at(12.0) == (R, Y)


def test_request_during_all_red_greens_the_requested_lane() -> None:
    rig = Rig()
    rig.run_until(11.5)  # all-red after A's yellow
    rig.run_until(13.0, "HB v=t p=B\n")
    assert rig.at(11.5) == (R, R)
    assert rig.at(12.0) == (R, G)
