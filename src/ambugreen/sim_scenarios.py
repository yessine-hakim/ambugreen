"""Scripted demo scenarios. They only schedule vehicles: every light change still comes from the
real PriorityDecider and UnoController."""

from dataclasses import dataclass

from ambugreen.schema import Lane


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    car_every_s: float | None  # mean gap between random cars per lane, None = no random traffic
    queues: tuple[tuple[Lane, int], ...]  # cars standing at the stop line at t = 0
    ambulances: tuple[tuple[float, Lane], ...]  # (spawn time in s, lane), in time order
    duration_s: float


QUIET_ROAD = Scenario("Quiet road", None, (), ((1.0, Lane.A),), 30.0)
# Lane A starts green, so lane B's queue waits at red; two cars keep the ambulance inside the zone.
RUSH_HOUR = Scenario("Rush hour", 1.5, ((Lane.B, 2),), ((0.0, Lane.B),), 40.0)
RED_LANE = Scenario("Ambulance on the red lane", 6.0, (), ((1.0, Lane.B),), 30.0)
# The second ambulance reaches the camera inside the 10 s cool-down that follows the first release.
BACK_TO_BACK = Scenario("Back to back", None, (), ((1.0, Lane.A), (10.0, Lane.A)), 60.0)

SCENARIOS: dict[int, Scenario] = {1: QUIET_ROAD, 2: RUSH_HOUR, 3: RED_LANE, 4: BACK_TO_BACK}
