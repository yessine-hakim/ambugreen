from collections.abc import Callable
from pathlib import Path

import pygame
import pytest

from ambugreen.schema import Lane
from ambugreen.sim_scenarios import SCENARIOS
from ambugreen.sim_world import SimReport, step
from ambugreen.simulation import (
    Demo,
    SimConfig,
    change_speed,
    make_demo,
    on_key,
    request_ambulance,
    reset,
    run_simulation,
    start_scenario,
    step_once,
    ticks_due,
    toggle_pause,
)
from ambugreen.uno import Phase

Images = tuple[list[Path], list[Path]]
Scorer = Callable[[Path], float]


@pytest.fixture
def demo(images: Images, fake_scorer: Scorer) -> Demo:
    config = SimConfig(600, False, None, 7, 20)
    return make_demo(config, fake_scorer, images[0], images[1])


def test_ticks_due() -> None:
    assert [ticks_due(0.5, f) for f in range(4)] == [1, 0, 1, 0]
    assert ticks_due(1, 3) == 1
    assert ticks_due(2, 7) == 2
    assert ticks_due(4, 0) == 4


def test_speed_clamps(demo: Demo) -> None:
    assert demo.controls.speed == 1
    for _ in range(10):
        change_speed(demo, 1)
    assert demo.controls.speed == 4
    for _ in range(10):
        change_speed(demo, -1)
    assert demo.controls.speed == 0.5


def test_step_key_only_works_when_paused(demo: Demo) -> None:
    step_once(demo)
    assert demo.controls.step_once is False
    toggle_pause(demo)
    step_once(demo)
    assert demo.controls.step_once is True


def test_reset_rebuilds_world(demo: Demo) -> None:
    old = demo.world
    request_ambulance(demo, Lane.A)
    request_ambulance(demo, Lane.B)
    for tick in range(200):
        step(demo.world, tick)
    demo.tick = 200
    reset(demo)
    assert demo.world is not old
    assert demo.world.vehicles == []
    assert demo.world.ambulances == 0
    assert demo.world.pending_ambulances == []
    assert demo.world.uno.phase is Phase.NORMAL_GREEN
    assert demo.tick == 0


def test_reset_keeps_scenario(demo: Demo) -> None:
    start_scenario(demo, 2)
    reset(demo)
    assert demo.world.scenario is SCENARIOS[2]


def test_start_scenario_loads_scenario(demo: Demo) -> None:
    start_scenario(demo, 3)
    assert demo.world.scenario is SCENARIOS[3]
    assert demo.scenario_key == 3
    start_scenario(demo, None)
    assert demo.world.scenario is None


def test_headless_scenario_via_run_simulation(images: Images, fake_scorer: Scorer) -> None:
    config = SimConfig(120, True, None, 7, 20, scenario=1)
    result = run_simulation(config, fake_scorer, images[0], images[1])
    assert result.ambulances == 1
    assert result.false_greens == 0


def finish(demo: Demo) -> None:
    demo.controls.end_card = SimReport(1, 0, 0.2)


def test_end_card_number_key_starts_that_scenario(demo: Demo) -> None:
    start_scenario(demo, 1)
    finish(demo)
    on_key(demo, pygame.K_2)
    assert demo.controls.end_card is None
    assert demo.world.scenario is SCENARIOS[2]


def test_end_card_reset_replays_same_scenario(demo: Demo) -> None:
    start_scenario(demo, 3)
    finish(demo)
    on_key(demo, pygame.K_r)
    assert demo.controls.end_card is None
    assert demo.world.scenario is SCENARIOS[3]


def test_end_card_other_key_continues_in_free_play(demo: Demo) -> None:
    start_scenario(demo, 3)
    finish(demo)
    on_key(demo, pygame.K_SPACE)
    assert demo.controls.end_card is None
    assert demo.world.scenario is None
    assert demo.controls.paused is False


def test_end_card_escape_quits(demo: Demo) -> None:
    finish(demo)
    on_key(demo, pygame.K_ESCAPE)
    assert demo.controls.running is False
