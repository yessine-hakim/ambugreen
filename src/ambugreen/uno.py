"""Uno traffic light state machine, written in Python so it can be simulated and tested."""

from dataclasses import dataclass
from enum import Enum, auto

from ambugreen.exceptions import ProtocolError
from ambugreen.protocol import decode_message
from ambugreen.schema import Lane, Light
from ambugreen.settings import UnoSettings

# Phase start times are sums of float steps; compare durations with a tolerance.
TIME_EPS_S = 1e-6


class Phase(Enum):
    NORMAL_GREEN = auto()
    NORMAL_YELLOW = auto()
    NORMAL_ALL_RED = auto()
    PRIO_CLEARING = auto()
    PRIO_ALL_RED = auto()
    PRIO_GREEN = auto()
    PRIO_EXIT_YELLOW = auto()
    PRIO_EXIT_ALL_RED = auto()


@dataclass(frozen=True, slots=True)
class PhaseSpec:
    light: Light  # light of the phase's lane; the other lane is always red
    duration: str  # name of the UnoSettings field holding the duration
    next: Phase
    flip_lane: bool = False  # next phase concerns the other lane


PHASES: dict[Phase, PhaseSpec] = {
    Phase.NORMAL_GREEN: PhaseSpec(Light.GREEN, "normal_green_s", Phase.NORMAL_YELLOW),
    Phase.NORMAL_YELLOW: PhaseSpec(Light.YELLOW, "yellow_s", Phase.NORMAL_ALL_RED),
    Phase.NORMAL_ALL_RED: PhaseSpec(Light.RED, "all_red_s", Phase.NORMAL_GREEN, flip_lane=True),
    Phase.PRIO_CLEARING: PhaseSpec(Light.YELLOW, "yellow_s", Phase.PRIO_ALL_RED),
    Phase.PRIO_ALL_RED: PhaseSpec(Light.RED, "all_red_s", Phase.PRIO_GREEN),
    Phase.PRIO_GREEN: PhaseSpec(Light.GREEN, "max_priority_s", Phase.PRIO_EXIT_YELLOW),
    Phase.PRIO_EXIT_YELLOW: PhaseSpec(Light.YELLOW, "yellow_s", Phase.PRIO_EXIT_ALL_RED),
    Phase.PRIO_EXIT_ALL_RED: PhaseSpec(Light.RED, "all_red_s", Phase.NORMAL_GREEN, flip_lane=True),
}

# A request dropped before its green falls back to the normal cycle at the same point.
PRIO_TO_NORMAL: dict[Phase, Phase] = {
    Phase.PRIO_CLEARING: Phase.NORMAL_YELLOW,
    Phase.PRIO_ALL_RED: Phase.NORMAL_ALL_RED,
}
PRIO_PHASES = frozenset(phase for phase in Phase if phase.name.startswith("PRIO"))


def other(lane: Lane) -> Lane:
    return Lane.B if lane is Lane.A else Lane.A


class UnoController:
    def __init__(self, settings: UnoSettings) -> None:
        self.settings = settings
        self.phase = Phase.NORMAL_GREEN
        self.lane = Lane.A
        self.started_s = 0.0
        self.request: Lane | None = None
        self.prio_lane = Lane.A  # lane served by the current or last priority sequence
        self.last_heartbeat_s = float("-inf")
        self.blocked_lane: Lane | None = None  # capped lane, not re-granted until it drops
        self.last_line = ""

    @property
    def lights(self) -> dict[Lane, Light]:
        lights = {lane: Light.RED for lane in Lane}
        lights[self.lane] = PHASES[self.phase].light
        return lights

    def on_line(self, now_s: float, line: str) -> None:
        self.last_line = line
        try:
            msg = decode_message(line)
        except ProtocolError:
            return  # a garbled line is not a heartbeat
        self.last_heartbeat_s = now_s
        self._set_request(msg.priority)

    def update(self, now_s: float) -> None:
        if now_s - self.last_heartbeat_s >= self.settings.heartbeat_timeout_s - TIME_EPS_S:
            self._set_request(None)
        self._drop_lost_priority(now_s)
        # grant before the timer: a request on the tick an all-red ends must not green the other lane
        self._grant_priority(now_s)
        self._advance_timer(now_s)

    def _set_request(self, lane: Lane | None) -> None:
        self.request = lane
        if lane != self.blocked_lane:
            self.blocked_lane = None

    def _enter(self, phase: Phase, lane: Lane, started_s: float) -> None:
        self.phase, self.lane, self.started_s = phase, lane, started_s

    def _drop_lost_priority(self, now_s: float) -> None:
        if self.phase not in (*PRIO_TO_NORMAL, Phase.PRIO_GREEN):
            return
        if self.request is self.prio_lane:
            return
        if self.phase is Phase.PRIO_GREEN:
            self._enter(Phase.PRIO_EXIT_YELLOW, self.lane, now_s)
        elif self.phase is Phase.PRIO_ALL_RED:
            # all-red then green for the lane that was about to get priority
            self._enter(Phase.NORMAL_ALL_RED, other(self.prio_lane), self.started_s)
        else:
            self._enter(PRIO_TO_NORMAL[self.phase], self.lane, self.started_s)

    def _advance_timer(self, now_s: float) -> None:
        spec = PHASES[self.phase]
        if now_s - self.started_s < getattr(self.settings, spec.duration) - TIME_EPS_S:
            return
        if self.phase is Phase.PRIO_GREEN:
            self.blocked_lane = self.lane
        lane = other(self.lane) if spec.flip_lane else self.lane
        if spec.next is Phase.PRIO_ALL_RED:
            lane = self.prio_lane
        self._enter(spec.next, lane, now_s)

    def _grant_priority(self, now_s: float) -> None:
        lane = self.request
        if lane is None or lane is self.blocked_lane or self.phase in PRIO_PHASES:
            return
        self.prio_lane = lane
        if self.phase is Phase.NORMAL_GREEN:
            if self.lane is lane:
                self._enter(Phase.PRIO_GREEN, lane, now_s)
            else:
                self._enter(Phase.PRIO_CLEARING, self.lane, now_s)
        elif self.phase is Phase.NORMAL_ALL_RED:
            self._enter(Phase.PRIO_ALL_RED, lane, self.started_s)
        else:
            # a running yellow keeps its start time instead of restarting
            self._enter(Phase.PRIO_CLEARING, self.lane, self.started_s)
