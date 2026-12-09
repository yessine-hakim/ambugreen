from collections.abc import Callable
from pathlib import Path

import pygame
import pytest

from ambugreen.schema import Lane, VehicleKind
from ambugreen.sim_draw import (
    BOX_CONFIRMED,
    BOX_COOLING,
    BOX_WATCHING,
    KEY_HELP,
    PANEL_PX,
    SHADOW_PX,
    camera_box,
    draw_frame,
    make_view,
    paint_vehicle,
    scenario_keys,
    stat_lines,
)
from ambugreen.sim_scenarios import SCENARIOS
from ambugreen.sim_world import (
    KIND_LENGTH_PX,
    VEHICLE_WIDTH_PX,
    WORLD_PX,
    SimReport,
    make_world,
    step,
)

pytestmark = pytest.mark.usefixtures("pygame_ready")


@pytest.mark.parametrize("kind", list(VehicleKind))
def test_paint_vehicle_every_kind(kind: VehicleKind) -> None:
    sprite = paint_vehicle(kind, (47, 111, 214), braking=False, flash_on=True)
    assert sprite.get_size() == (VEHICLE_WIDTH_PX + SHADOW_PX, KIND_LENGTH_PX[kind] + SHADOW_PX)


def test_braking_changes_tail_lights() -> None:
    calm = paint_vehicle(VehicleKind.SEDAN, (47, 111, 214), braking=False, flash_on=True)
    braking = paint_vehicle(VehicleKind.SEDAN, (47, 111, 214), braking=True, flash_on=True)
    assert pygame.image.tobytes(calm, "RGBA") != pygame.image.tobytes(braking, "RGBA")


def test_ambulance_light_bar_flashes() -> None:
    on = paint_vehicle(VehicleKind.AMBULANCE, (246, 246, 246), braking=False, flash_on=True)
    off = paint_vehicle(VehicleKind.AMBULANCE, (246, 246, 246), braking=False, flash_on=False)
    assert pygame.image.tobytes(on, "RGBA") != pygame.image.tobytes(off, "RGBA")


def test_draw_frame_with_help_and_end_card(
    images: tuple[list[Path], list[Path]], fake_scorer: Callable[[Path], float]
) -> None:
    world = make_world(fake_scorer, images[0], images[1], seed=3, ambulance_every_s=1.0)
    for tick in range(60):
        step(world, tick)
    view = make_view()
    view.help_visible = True
    view.end_card = SimReport(1, 0, 0.4, 5, 1)
    surface = pygame.Surface((WORLD_PX + PANEL_PX, WORLD_PX))
    draw_frame(surface, world, view, 2.0)
    assert surface.get_at((5, 5)) != pygame.Color(0, 0, 0, 255)


def test_scenario_keys_name_every_scenario_in_key_order() -> None:
    assert scenario_keys() == [(str(key), SCENARIOS[key].name) for key in sorted(SCENARIOS)]


def test_help_lists_each_scenario_key() -> None:
    assert ("3", SCENARIOS[3].name) in KEY_HELP


def test_panel_shows_ambulances_served_and_wait_for_green(
    images: tuple[list[Path], list[Path]], fake_scorer: Callable[[Path], float]
) -> None:
    world = make_world(fake_scorer, images[0], images[1], seed=3, ambulance_every_s=1e9)
    world.ambulances, world.delays = 2, [4.2]
    lines = stat_lines(world, make_view())
    assert "Ambulances given priority: 1 of 2" in lines
    assert "Mean wait for green: 4.2 s" in lines


@pytest.mark.parametrize("lane", list(Lane))
def test_camera_box_colour_shows_what_the_pi_thinks(
    images: tuple[list[Path], list[Path]], fake_scorer: Callable[[Path], float], lane: Lane
) -> None:
    world = make_world(fake_scorer, images[0], images[1], seed=3, ambulance_every_s=1e9)
    view, surface = make_view(), pygame.Surface((WORLD_PX + PANEL_PX, WORLD_PX))
    tracker, corner = world.decider.trackers[lane], camera_box(world, lane).topleft
    draw_frame(surface, world, view, 0.0)
    assert surface.get_at(corner)[:3] == BOX_WATCHING
    tracker.cooldown_until = 10.0
    draw_frame(surface, world, view, 9.0)
    assert surface.get_at(corner)[:3] == BOX_COOLING
    draw_frame(surface, world, view, 10.0)
    assert surface.get_at(corner)[:3] == BOX_WATCHING
    tracker.confirmed = True
    draw_frame(surface, world, view, 11.0)
    assert surface.get_at(corner)[:3] == BOX_CONFIRMED
