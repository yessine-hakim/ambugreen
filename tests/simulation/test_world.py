from collections.abc import Callable
from pathlib import Path

import pytest

from ambugreen.exceptions import DatasetError
from ambugreen.schema import Lane, VehicleKind
from ambugreen.sim_world import (
    KIND_LENGTH_PX,
    STOP_S,
    VEHICLE_GAP_PX,
    Vehicle,
    World,
    make_world,
    model_tally,
    score_image,
    step,
)

Images = tuple[list[Path], list[Path]]


def quiet_world(images: Images, scorer: Callable[[Path], float]) -> World:
    """A world with no random traffic and no scheduled ambulance."""
    ambulance_images, normal_images = images
    world = make_world(scorer, ambulance_images, normal_images, seed=7, ambulance_every_s=1e9)
    world.next_car_s = {lane: float("inf") for lane in Lane}
    return world


def add(world: World, lane: Lane, s: float, kind: VehicleKind) -> Vehicle:
    vehicle = Vehicle(lane, s, 110.0, world.normal_images[0], kind, (60, 110, 220))
    world.vehicles.append(vehicle)
    return vehicle


def run(world: World, seconds: float) -> None:
    hz = world.settings.simulation.tick_hz
    for tick in range(int(seconds * hz)):
        step(world, tick)


def test_make_world_rejects_empty_normal_images(
    images: Images, fake_scorer: Callable[[Path], float]
) -> None:
    with pytest.raises(DatasetError, match="normal_images is empty"):
        make_world(fake_scorer, images[0], [], seed=1, ambulance_every_s=20)


def test_queued_vehicles_keep_their_own_length_gap(
    images: Images, fake_scorer: Callable[[Path], float]
) -> None:
    world = quiet_world(images, fake_scorer)  # lane A starts green, so lane B waits at red
    front = add(world, Lane.B, 120.0, VehicleKind.VAN)
    back = add(world, Lane.B, 0.0, VehicleKind.HATCHBACK)
    run(world, 5)
    assert front.s - back.s >= KIND_LENGTH_PX[VehicleKind.VAN] + VEHICLE_GAP_PX - 1e-6
    assert front.s - back.s < KIND_LENGTH_PX[VehicleKind.VAN] + VEHICLE_GAP_PX + 1


def test_stopped_vehicle_is_braking(images: Images, fake_scorer: Callable[[Path], float]) -> None:
    world = quiet_world(images, fake_scorer)
    stopped = add(world, Lane.B, STOP_S - 100.0, VehicleKind.SEDAN)
    moving = add(world, Lane.A, 0.0, VehicleKind.TAXI)
    run(world, 2)
    assert stopped.braking is True
    assert moving.braking is False


def test_model_tally_counts_hits_and_misses(images: Images) -> None:
    ambulance_images, normal_images = images
    scores = {
        ambulance_images[0]: 0.9,  # hit
        ambulance_images[1]: 0.2,  # miss
        normal_images[0]: 0.1,  # hit
        normal_images[1]: 0.7,  # miss
    }
    world = make_world(scores.__getitem__, ambulance_images, normal_images, 1, 20)
    for path in scores:
        score_image(world, path)
    assert model_tally(world) == (2, 2)
