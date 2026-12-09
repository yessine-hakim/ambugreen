from collections.abc import Callable
from pathlib import Path

import pytest

from ambugreen.schema import Lane, Light
from ambugreen.settings import get_settings
from ambugreen.sim_scenarios import SCENARIOS, Scenario
from ambugreen.sim_world import (
    STOP_S,
    World,
    in_zone,
    make_world,
    run_headless,
    scenario_finished,
    step,
)
from ambugreen.uno import Phase

Images = tuple[list[Path], list[Path]]
Scorer = Callable[[Path], float]


def scenario_world(images: Images, scorer: Scorer, scenario: Scenario) -> World:
    return make_world(scorer, images[0], images[1], seed=7, ambulance_every_s=20, scenario=scenario)


def ticks(world: World, scenario: Scenario) -> range:
    return range(int(scenario.duration_s * world.settings.simulation.tick_hz))


@pytest.mark.parametrize("key", [1, 2, 3, 4])
def test_every_scenario_serves_its_ambulances(
    images: Images, fake_scorer: Scorer, key: int
) -> None:
    scenario = SCENARIOS[key]
    world = scenario_world(images, fake_scorer, scenario)
    result = run_headless(world, scenario.duration_s)
    assert result.ambulances == len(scenario.ambulances)
    assert result.served == len(scenario.ambulances)
    assert result.false_greens == 0
    assert scenario_finished(world)


def test_scenario_names() -> None:
    assert [SCENARIOS[k].name for k in (1, 2, 3, 4)] == [
        "Quiet road",
        "Rush hour",
        "Ambulance on the red lane",
        "Back to back",
    ]


def test_rush_hour_ambulance_waits_behind_queue(images: Images, fake_scorer: Scorer) -> None:
    scenario = SCENARIOS[2]
    world = scenario_world(images, fake_scorer, scenario)
    queued = [v for v in world.vehicles if v.lane is Lane.B]
    assert len(queued) >= 2
    hz = world.settings.simulation.tick_hz
    first_b_green: float | None = None
    for tick in ticks(world, scenario):
        step(world, tick)
        if first_b_green is None and world.uno.lights[Lane.B] is Light.GREEN:
            first_b_green = tick / hz
    ambulance_entries = [v.entered_s for v in world.vehicles if v.ambulance]
    assert world.ambulances == 1
    assert first_b_green is not None
    # the queue only moves because the ambulance was seen: it entered the zone before any B green
    assert all(entry is None or entry < first_b_green for entry in ambulance_entries)
    assert all(v.s > 0 for v in queued)


def test_red_lane_scenario_hands_over_through_yellow_and_all_red(
    images: Images, fake_scorer: Scorer
) -> None:
    scenario = SCENARIOS[3]
    world = scenario_world(images, fake_scorer, scenario)
    phases: list[Phase] = []
    for tick in ticks(world, scenario):
        step(world, tick)
        if not phases or phases[-1] is not world.uno.phase:
            phases.append(world.uno.phase)
    wanted = [Phase.PRIO_CLEARING, Phase.PRIO_ALL_RED, Phase.PRIO_GREEN]
    start = phases.index(Phase.PRIO_CLEARING)
    assert phases[start : start + 3] == wanted


def test_back_to_back_second_ambulance_hits_cooldown(images: Images, fake_scorer: Scorer) -> None:
    scenario = SCENARIOS[4]
    world = scenario_world(images, fake_scorer, scenario)
    hz = world.settings.simulation.tick_hz
    cooled: list[bool] = []
    seen: set[int] = set()
    for tick in ticks(world, scenario):
        step(world, tick)
        for v in world.vehicles:
            if v.ambulance and id(v) not in seen and in_zone(world, v):
                seen.add(id(v))
                cooled.append(world.decider.trackers[Lane.A].cooldown_until > tick / hz)
        if scenario_finished(world):
            break
    assert cooled == [False, True]
    assert scenario_finished(world)


def test_scenario_run_ends_at_duration(images: Images, fake_scorer: Scorer) -> None:
    late = Scenario("Late", None, (), ((100.0, Lane.A),), 10.0)
    world = scenario_world(images, fake_scorer, late)
    result = run_headless(world, late.duration_s)
    assert result.ambulances == 0
    assert not scenario_finished(world)


def test_delay_runs_until_the_priority_green(images: Images, fake_scorer: Scorer) -> None:
    result = run_headless(scenario_world(images, fake_scorer, SCENARIOS[3]), 30.0)
    assert result.mean_delay_s is not None
    assert result.mean_delay_s >= 4.0  # yellow 3 s + all red 1 s


def score_nothing(path: Path) -> float:
    return 0.05


@pytest.mark.parametrize("key", [1, 2, 3, 4])
def test_missed_ambulances_are_not_served(images: Images, key: int) -> None:
    scenario = SCENARIOS[key]  # in scenario 1 the ambulance drives through on an ordinary green
    result = run_headless(scenario_world(images, score_nothing, scenario), scenario.duration_s)
    assert result.ambulances == len(scenario.ambulances)
    assert result.served == 0
    assert result.mean_delay_s is None


def test_cameras_see_ambulances_four_seconds_ahead() -> None:
    sim = get_settings().simulation
    assert sim.camera_zone_px / sim.ambulance_speed_px_s >= 4.0
    assert sim.camera_zone_px <= STOP_S  # the zone fits on the visible road
