import pytest

from ambugreen.decision import PriorityDecider
from ambugreen.protocol import encode_message
from ambugreen.schema import Lane, PiMessage
from ambugreen.settings import get_settings
from ambugreen.uno import Phase, UnoController

FRAME_S = 0.1


class Feed:
    """Feeds frames 0.1 s apart into a fresh decider."""

    def __init__(self) -> None:
        self.decider = PriorityDecider(get_settings().decision)
        self.frame = 0

    @property
    def now(self) -> float:
        return self.frame * FRAME_S

    def step(self, a: float | None, b: float | None = 0.0) -> Lane | None:
        result = self.decider.update(self.now, {Lane.A: a, Lane.B: b})
        self.frame += 1
        return result

    def run(self, seconds: float, a: float | None, b: float | None = 0.0) -> Lane | None:
        result = None
        for _ in range(round(seconds / FRAME_S)):
            result = self.step(a, b)
        return result


def test_confirms_after_three_frames() -> None:
    feed = Feed()
    assert feed.step(0.9) is None
    assert feed.step(0.9) is None
    assert feed.step(0.9) is Lane.A


def test_single_low_frame_resets_confirmation() -> None:
    feed = Feed()
    results = [feed.step(score) for score in (0.9, 0.9, 0.1, 0.9, 0.9)]
    assert results == [None] * 5


def test_releases_after_three_seconds_low() -> None:
    feed = Feed()
    feed.run(0.3, 0.9)
    assert feed.run(2.9, 0.1) is Lane.A  # 29 low frames span 2.8 s
    assert feed.step(0.1) is Lane.A  # 2.9 s low
    assert feed.step(0.1) is None  # 3.0 s low


def test_cooldown_blocks_reconfirm() -> None:
    feed = Feed()
    feed.run(0.3, 0.9)
    feed.run(3.1, 0.1)  # released on the last frame
    assert feed.run(9.9, 0.9) is None
    assert feed.run(0.4, 0.9) is Lane.A


def test_first_confirmed_wins_then_handover() -> None:
    feed = Feed()
    feed.run(0.3, 0.9, 0.0)
    assert feed.run(0.5, 0.9, 0.9) is Lane.A
    assert feed.run(2.9, 0.1, 0.9) is Lane.A
    assert feed.run(0.2, 0.1, 0.9) is Lane.B


def test_lost_stream_drops_priority() -> None:
    feed = Feed()
    feed.run(0.3, 0.9)
    assert feed.step(None) is None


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


def test_lost_frame_does_not_bring_a_stuck_lane_back() -> None:
    feed = Feed()
    feed.run(0.3, 0.9)
    assert feed.run(30.0, 0.9) is None  # given up
    feed.run(0.2, None)
    assert feed.run(5.0, 0.9) is None
    feed.run(3.1, 0.1)  # a real release still lets it recover
    assert feed.run(9.9, 0.9) is None
    assert feed.run(0.5, 0.9) is Lane.A
