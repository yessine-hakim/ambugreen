from collections.abc import Callable
from pathlib import Path

import pytest

from ambugreen.schema import Lane, VehicleKind
from ambugreen.sim_caption import caption
from ambugreen.sim_world import STOP_S, Vehicle, World, make_world
from ambugreen.uno import Phase

Images = tuple[list[Path], list[Path]]


@pytest.fixture
def world(images: Images, fake_scorer: Callable[[Path], float]) -> World:
    return make_world(fake_scorer, images[0], images[1], seed=1, ambulance_every_s=1e9)


def ambulance_in_zone(world: World, lane: Lane) -> None:
    image = world.ambulance_images[0]
    world.vehicles.append(
        Vehicle(lane, STOP_S - 20, 150.0, image, VehicleKind.AMBULANCE, (246, 246, 246))
    )


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        (Phase.PRIO_GREEN, "green for the ambulance"),
        (Phase.PRIO_CLEARING, "clearing lane"),
        (Phase.PRIO_ALL_RED, "all red"),
        (Phase.PRIO_EXIT_YELLOW, "priority over: back to the normal cycle"),
        (Phase.PRIO_EXIT_ALL_RED, "priority over: back to the normal cycle"),
    ],
)
def test_caption_priority_phases(world: World, phase: Phase, expected: str) -> None:
    world.uno.phase = phase
    world.uno.lane = Lane.B
    assert expected in caption(world, 5.0).lower()


def test_caption_cooldown_shows_seconds_left(world: World) -> None:
    ambulance_in_zone(world, Lane.A)
    world.decider.trackers[Lane.A].cooldown_until = 11.0
    text = caption(world, 5.0)
    assert "cool-down" in text
    assert "6 s" in text


def test_caption_sees_ambulance_while_confirming(world: World) -> None:
    ambulance_in_zone(world, Lane.B)
    world.scores[Lane.B] = 0.94
    world.decider.trackers[Lane.B].consecutive_high = 2
    text = caption(world, 5.0)
    assert "sees an ambulance" in text
    assert "94%" in text
    assert "confirming 2/3" in text


def test_caption_normal_cycle_names_green_lane(world: World) -> None:
    text = caption(world, 0.0)
    assert "Normal cycle" in text
    assert "lane A" in text


def test_caption_exit_never_claims_the_ambulance_got_through(world: World) -> None:
    # the exit phases also follow the 30 s cap or a dropped request, with the ambulance still waiting
    world.uno.phase = Phase.PRIO_EXIT_YELLOW
    assert "through" not in caption(world, 5.0).lower()
