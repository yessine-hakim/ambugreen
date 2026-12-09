"""World state and step functions of the 2-lane simulation (no drawing).

Lane A runs west -> east, lane B south -> north. Each lane has one camera whose zone ends at its
stop line. Every camera frame is scored by `scorer` (the int8 model), the scores go through
PriorityDecider, the decision is encoded as a serial line, and UnoController drives the lights
that the vehicles obey.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from ambugreen.decision import PriorityDecider
from ambugreen.exceptions import DatasetError
from ambugreen.protocol import encode_message
from ambugreen.schema import Lane, Light, PiMessage, VehicleKind
from ambugreen.settings import Settings, get_settings
from ambugreen.sim_scenarios import Scenario
from ambugreen.uno import Phase, UnoController

# Geometry in pixels, shared by movement and drawing (presentation scale, not behaviour to tune).
# The crossing sits in the top-right corner: long approach roads, short exits, a window that fits.
WORLD_PX = 760
CENTER_X = 660
CENTER_Y = WORLD_PX - CENTER_X  # both lanes travel the same distance to the crossing
ROAD_PX = 70
VEHICLE_GAP_PX = 14
VEHICLE_WIDTH_PX = 28
# distance along a lane from its spawn edge to the stop line, leaving room for a crosswalk
STOP_S = CENTER_X - ROAD_PX // 2 - 22

KIND_LENGTH_PX: dict[VehicleKind, int] = {
    VehicleKind.SEDAN: 50,
    VehicleKind.HATCHBACK: 42,
    VehicleKind.TAXI: 50,
    VehicleKind.VAN: 56,
    VehicleKind.AMBULANCE: 60,
}
CAR_KINDS = (VehicleKind.SEDAN, VehicleKind.HATCHBACK, VehicleKind.TAXI, VehicleKind.VAN)
CAR_RGB = [(47, 111, 214), (224, 123, 34), (138, 143, 152), (150, 60, 160), (40, 150, 150)]
TAXI_RGB = (242, 194, 48)
AMBULANCE_RGB = (246, 246, 246)


@dataclass(frozen=True, slots=True)
class SimReport:
    ambulances: int  # ambulances that entered a camera zone
    false_greens: int  # priority requests sent for a lane with no ambulance on it
    mean_delay_s: float | None  # camera-zone entry -> priority green, None if none served
    hits: int = 0  # distinct photos the model classified right
    misses: int = 0  # distinct photos the model classified wrong
    served: int = 0  # ambulances that got a priority green


@dataclass(slots=True)
class Vehicle:
    lane: Lane
    s: float  # front bumper position along the lane
    speed: float
    image: Path
    kind: VehicleKind
    colour: tuple[int, int, int]
    braking: bool = False
    entered_s: float | None = None
    delay_s: float | None = None

    @property
    def ambulance(self) -> bool:
        return self.kind is VehicleKind.AMBULANCE

    @property
    def length(self) -> int:
        return KIND_LENGTH_PX[self.kind]

    @property
    def clear_s(self) -> float:
        """Position at which the vehicle has fully left the crossing."""
        return STOP_S + ROAD_PX + self.length


@dataclass(slots=True)
class World:
    """Mutable simulation state shared by the step functions."""

    settings: Settings
    scorer: Callable[[Path], float]
    ambulance_images: list[Path]
    normal_images: list[Path]
    ambulance_every_s: float
    rng: random.Random
    decider: PriorityDecider
    uno: UnoController
    scenario: Scenario | None = None
    car_every_s: float | None = None  # None = no random traffic
    ambulance_schedule: list[tuple[float, Lane]] = field(default_factory=list)
    model_version: str = "sim"
    vehicles: list[Vehicle] = field(default_factory=list)
    next_car_s: dict[Lane, float] = field(default_factory=dict)
    next_ambulance_s: float = 0.0
    next_ambulance_lane: Lane = Lane.A
    pending_ambulances: list[Lane] = field(default_factory=list)
    score_cache: dict[Path, float] = field(default_factory=dict)
    camera_image: dict[Lane, Path] = field(default_factory=dict)
    scores: dict[Lane, float | None] = field(default_factory=dict)
    priority: Lane | None = None
    last_sent: Lane | None = None
    last_line: str = ""
    ambulances: int = 0
    false_greens: int = 0
    delays: list[float] = field(default_factory=list)


def make_world(
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
    seed: int,
    ambulance_every_s: float,
    scenario: Scenario | None = None,
) -> World:
    if not normal_images:
        raise DatasetError("normal_images is empty: the cameras need a normal photo")
    settings = get_settings()
    world = World(
        settings=settings,
        scorer=scorer,
        ambulance_images=ambulance_images,
        normal_images=normal_images,
        ambulance_every_s=ambulance_every_s,
        rng=random.Random(seed),
        decider=PriorityDecider(settings.decision),
        uno=UnoController(settings.uno),
        scenario=scenario,
        car_every_s=settings.simulation.car_every_s if scenario is None else scenario.car_every_s,
    )
    world.next_car_s = {lane: first_car_s(world) for lane in Lane}
    world.next_ambulance_s = ambulance_every_s / 2
    if scenario is not None:
        world.ambulance_schedule = list(scenario.ambulances)
        for lane, count in scenario.queues:
            fill_queue(world, lane, count)
    # with no vehicle in the zone each camera sees its empty road: a fixed normal image
    world.camera_image = {lane: default_image(world, lane) for lane in Lane}
    return world


# ---------------------------------------------------------------- traffic


def first_car_s(world: World) -> float:
    if world.car_every_s is None:
        return float("inf")
    return world.rng.uniform(0, world.car_every_s)


def fill_queue(world: World, lane: Lane, count: int) -> None:
    s = float(STOP_S)
    for _ in range(count):
        car = random_car(world, lane, s)
        world.vehicles.append(car)
        s -= car.length + VEHICLE_GAP_PX


def spawn_free(world: World, lane: Lane) -> bool:
    # a newcomer's front bumper starts at s = 0, so the vehicle ahead's rear must be a gap past it
    return all(v.s - v.length >= VEHICLE_GAP_PX for v in world.vehicles if v.lane is lane)


def schedule_ambulances(world: World, now_s: float) -> None:
    if world.scenario is not None:
        while world.ambulance_schedule and world.ambulance_schedule[0][0] <= now_s:
            world.pending_ambulances.append(world.ambulance_schedule.pop(0)[1])
        return
    if now_s >= world.next_ambulance_s:
        world.pending_ambulances.append(world.next_ambulance_lane)
        world.next_ambulance_lane = Lane.B if world.next_ambulance_lane is Lane.A else Lane.A
        world.next_ambulance_s += world.ambulance_every_s


def random_car(world: World, lane: Lane, s: float) -> Vehicle:
    kind = world.rng.choice(CAR_KINDS)
    colour = TAXI_RGB if kind is VehicleKind.TAXI else world.rng.choice(CAR_RGB)
    image = world.rng.choice(world.normal_images)
    return Vehicle(lane, s, world.settings.simulation.car_speed_px_s, image, kind, colour)


def spawn_vehicles(world: World, now_s: float) -> None:
    sim = world.settings.simulation
    for lane in Lane:
        if not spawn_free(world, lane):
            continue
        if lane in world.pending_ambulances:
            world.pending_ambulances.remove(lane)
            image = world.rng.choice(world.ambulance_images)
            world.vehicles.append(
                Vehicle(
                    lane,
                    0.0,
                    sim.ambulance_speed_px_s,
                    image,
                    VehicleKind.AMBULANCE,
                    AMBULANCE_RGB,
                )
            )
        elif world.car_every_s is not None and now_s >= world.next_car_s[lane]:
            world.vehicles.append(random_car(world, lane, 0.0))
            world.next_car_s[lane] = now_s + world.rng.expovariate(1 / world.car_every_s)


def front_position(v: Vehicle) -> float:
    return v.s


def move_vehicles(world: World, dt_s: float) -> None:
    lights = world.uno.lights
    for lane in Lane:
        ahead: Vehicle | None = None
        lane_vehicles = [v for v in world.vehicles if v.lane is lane]
        for v in sorted(lane_vehicles, key=front_position, reverse=True):
            free = v.speed * dt_s
            limit = v.s + free
            if ahead is not None:
                limit = min(limit, ahead.s - ahead.length - VEHICLE_GAP_PX)
            if lights[lane] is not Light.GREEN and v.s <= STOP_S:
                limit = min(limit, STOP_S)  # stop on red or yellow before the line
            moved = max(0.0, limit - v.s)
            v.s += moved
            v.braking = moved < 0.5 * free  # drives the brake lights only
            ahead = v
    world.vehicles = [v for v in world.vehicles if v.s < WORLD_PX + 2 * v.length]


# ---------------------------------------------------------------- Pi side


def zone_start(world: World) -> float:
    return STOP_S - world.settings.simulation.camera_zone_px


def in_zone(world: World, v: Vehicle) -> bool:
    return zone_start(world) <= v.s <= STOP_S + v.length


def camera_frame(world: World, lane: Lane) -> Path:
    seen = [v for v in world.vehicles if v.lane is lane and in_zone(world, v)]
    ambulances = [v for v in seen if v.ambulance]
    if ambulances:
        return ambulances[0].image
    if seen:
        return max(seen, key=front_position).image  # nearest to the stop line
    return default_image(world, lane)


def default_image(world: World, lane: Lane) -> Path:
    return world.normal_images[0] if lane is Lane.A else world.normal_images[-1]


def score_image(world: World, path: Path) -> float:
    if path not in world.score_cache:
        world.score_cache[path] = world.scorer(path)
    return world.score_cache[path]


def track_zone_entries(world: World, now_s: float) -> None:
    for v in world.vehicles:
        if v.ambulance and v.entered_s is None and in_zone(world, v):
            v.entered_s = now_s
            world.ambulances += 1


def camera_step(world: World, now_s: float) -> None:
    track_zone_entries(world, now_s)
    for lane in Lane:
        world.camera_image[lane] = camera_frame(world, lane)
        world.scores[lane] = score_image(world, world.camera_image[lane])
    world.priority = world.decider.update(now_s, world.scores)


def record_line_metrics(world: World) -> None:
    lane = world.priority
    if lane is not None and lane is not world.last_sent:
        waiting = [v for v in world.vehicles if v.lane is lane and v.ambulance and v.s < v.clear_s]
        if not waiting:
            world.false_greens += 1
    world.last_sent = lane


def record_priority_green(world: World, now_s: float) -> None:
    if world.uno.phase is not Phase.PRIO_GREEN:
        return
    for v in world.vehicles:
        waiting = v.lane is world.uno.lane and v.entered_s is not None and v.delay_s is None
        if waiting and v.s < v.clear_s:
            v.delay_s = now_s - v.entered_s
            world.delays.append(v.delay_s)


def heartbeat_step(world: World, now_s: float) -> None:
    world.last_line = encode_message(PiMessage(world.model_version, world.priority))
    world.uno.on_line(now_s, world.last_line)
    record_line_metrics(world)


def step(world: World, tick: int) -> None:
    sim, pi = world.settings.simulation, world.settings.pi
    now_s = tick / sim.tick_hz
    schedule_ambulances(world, now_s)
    spawn_vehicles(world, now_s)
    move_vehicles(world, 1 / sim.tick_hz)
    if tick % max(1, round(sim.tick_hz / pi.fps)) == 0:
        camera_step(world, now_s)
    if tick % max(1, round(sim.tick_hz * pi.heartbeat_period_s)) == 0:
        heartbeat_step(world, now_s)
    world.uno.update(now_s)
    record_priority_green(world, now_s)


# ---------------------------------------------------------------- results


def scenario_finished(world: World) -> bool:
    """A scenario ends once every scheduled ambulance has been spawned and has left the map."""
    if world.scenario is None or world.ambulance_schedule or world.pending_ambulances:
        return False
    return not any(v.ambulance for v in world.vehicles)


def run_headless(world: World, duration_s: float) -> SimReport:
    hz = world.settings.simulation.tick_hz
    for tick in range(round(duration_s * hz)):
        step(world, tick)
        if scenario_finished(world):
            break
    return report(world)


def model_tally(world: World) -> tuple[int, int]:
    """(hits, misses) of the model over the distinct photos it has scored."""
    threshold = world.settings.decision.trigger_threshold
    ambulance_set = set(world.ambulance_images)
    hits = sum(
        (score >= threshold) == (path in ambulance_set) for path, score in world.score_cache.items()
    )
    return hits, len(world.score_cache) - hits


def report(world: World) -> SimReport:
    hits, misses = model_tally(world)
    delay = mean(world.delays) if world.delays else None
    return SimReport(world.ambulances, world.false_greens, delay, hits, misses, len(world.delays))
