"""2-lane crossing simulation driven by the real Pi decision logic and Uno state machine.

Lane A runs west -> east, lane B south -> north. Each lane has one camera whose zone ends at its
stop line. Every camera frame is scored by `scorer` (the int8 model in the notebook), the scores go
through PriorityDecider, the decision is encoded as a serial line, and UnoController drives the
lights that the vehicles obey.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from statistics import mean

import pygame
from PIL import Image

from ambugreen.decision import PriorityDecider
from ambugreen.protocol import encode_message
from ambugreen.schema import Lane, Light, PiMessage
from ambugreen.settings import Settings, get_settings
from ambugreen.uno import UnoController

# Drawing geometry in pixels (presentation only, not behaviour to tune).
WORLD_PX = 700
PANEL_PX = 320
CENTER_PX = WORLD_PX // 2
ROAD_PX = 70
VEHICLE_LEN_PX = 34
VEHICLE_GAP_PX = 14
STOP_S = CENTER_PX - ROAD_PX // 2 - 8  # distance along a lane from its spawn edge to the stop line
CLEAR_S = STOP_S + ROAD_PX + VEHICLE_LEN_PX  # the vehicle has fully left the crossing
EXIT_S = WORLD_PX + VEHICLE_LEN_PX
GIF_EVERY_TICKS = 6
GIF_SCALE = 0.5

LIGHT_RGB = {Light.RED: (220, 40, 40), Light.YELLOW: (240, 190, 20), Light.GREEN: (40, 200, 70)}
CAR_RGB = [(60, 110, 220), (230, 120, 30), (120, 120, 130), (150, 60, 160), (40, 150, 150)]


@dataclass(frozen=True, slots=True)
class SimConfig:
    duration_s: float
    headless: bool
    gif_path: Path | None
    seed: int
    ambulance_every_s: float


@dataclass(frozen=True, slots=True)
class SimReport:
    ambulances: int  # ambulances that entered a camera zone
    false_greens: int  # priority requests sent for a lane with no ambulance on it
    mean_delay_s: float | None  # camera-zone entry -> first p=<lane> line, None if none served


@dataclass(slots=True)
class Vehicle:
    lane: Lane
    s: float  # front bumper position along the lane
    speed: float
    image: Path
    ambulance: bool
    colour: tuple[int, int, int]
    entered_s: float | None = None
    delay_s: float | None = None


@dataclass(slots=True)
class World:
    """Mutable simulation state shared by the step functions."""

    settings: Settings
    config: SimConfig
    scorer: Callable[[Path], float]
    ambulance_images: list[Path]
    normal_images: list[Path]
    rng: random.Random
    decider: PriorityDecider
    uno: UnoController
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
    pi_alive: bool = True
    lost_stream_a: bool = False
    paused: bool = False
    running: bool = True
    ambulances: int = 0
    false_greens: int = 0
    delays: list[float] = field(default_factory=list)


def make_world(
    config: SimConfig,
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
) -> World:
    settings = get_settings()
    world = World(
        settings=settings,
        config=config,
        scorer=scorer,
        ambulance_images=ambulance_images,
        normal_images=normal_images,
        rng=random.Random(config.seed),
        decider=PriorityDecider(settings.decision),
        uno=UnoController(settings.uno),
    )
    world.next_car_s = {
        lane: world.rng.uniform(0, settings.simulation.car_every_s) for lane in Lane
    }
    world.next_ambulance_s = config.ambulance_every_s / 2
    # with no vehicle in the zone each camera sees its empty road: a fixed normal image
    world.camera_image = {lane: default_image(world, lane) for lane in Lane}
    return world


# ---------------------------------------------------------------- world update


def spawn_free(world: World, lane: Lane) -> bool:
    return all(v.s > VEHICLE_LEN_PX + VEHICLE_GAP_PX for v in world.vehicles if v.lane is lane)


def schedule_ambulances(world: World, now_s: float) -> None:
    if now_s >= world.next_ambulance_s:
        world.pending_ambulances.append(world.next_ambulance_lane)
        world.next_ambulance_lane = Lane.B if world.next_ambulance_lane is Lane.A else Lane.A
        world.next_ambulance_s += world.config.ambulance_every_s


def spawn_vehicles(world: World, now_s: float) -> None:
    sim = world.settings.simulation
    for lane in Lane:
        if not spawn_free(world, lane):
            continue
        if lane in world.pending_ambulances:
            world.pending_ambulances.remove(lane)
            image = world.rng.choice(world.ambulance_images)
            world.vehicles.append(
                Vehicle(lane, 0.0, sim.ambulance_speed_px_s, image, True, (245, 245, 245))
            )
        elif now_s >= world.next_car_s[lane]:
            image = world.rng.choice(world.normal_images)
            colour = world.rng.choice(CAR_RGB)
            world.vehicles.append(Vehicle(lane, 0.0, sim.car_speed_px_s, image, False, colour))
            world.next_car_s[lane] = now_s + world.rng.expovariate(1 / sim.car_every_s)


def move_vehicles(world: World, dt_s: float) -> None:
    lights = world.uno.lights
    for lane in Lane:
        ahead: Vehicle | None = None
        for v in sorted((v for v in world.vehicles if v.lane is lane), key=lambda v: -v.s):
            limit = v.s + v.speed * dt_s
            if ahead is not None:
                limit = min(limit, ahead.s - VEHICLE_LEN_PX - VEHICLE_GAP_PX)
            if lights[lane] is not Light.GREEN and v.s <= STOP_S:
                limit = min(limit, STOP_S)  # stop on red or yellow before the line
            v.s = max(v.s, limit)
            ahead = v
    world.vehicles = [v for v in world.vehicles if v.s < EXIT_S + VEHICLE_LEN_PX]


# ---------------------------------------------------------------- Pi side


def zone_start(world: World) -> float:
    return STOP_S - world.settings.simulation.camera_zone_px


def in_zone(world: World, v: Vehicle) -> bool:
    return zone_start(world) <= v.s <= STOP_S + VEHICLE_LEN_PX


def camera_frame(world: World, lane: Lane) -> Path:
    seen = [v for v in world.vehicles if v.lane is lane and in_zone(world, v)]
    ambulances = [v for v in seen if v.ambulance]
    if ambulances:
        return ambulances[0].image
    if seen:
        return max(seen, key=lambda v: v.s).image  # nearest to the stop line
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
    if world.lost_stream_a:
        world.scores[Lane.A] = None
    world.priority = world.decider.update(now_s, world.scores)


def record_line_metrics(world: World, now_s: float) -> None:
    lane = world.priority
    if lane is not None and lane is not world.last_sent:
        waiting = [v for v in world.vehicles if v.lane is lane and v.ambulance and v.s < CLEAR_S]
        if not waiting:
            world.false_greens += 1
    for v in world.vehicles:
        served = v.lane is lane and v.entered_s is not None and v.delay_s is None
        if served and v.s < CLEAR_S:
            v.delay_s = now_s - v.entered_s
            world.delays.append(v.delay_s)
    world.last_sent = lane


def heartbeat_step(world: World, now_s: float) -> None:
    if not world.pi_alive:
        return
    world.last_line = encode_message(PiMessage(world.model_version, world.priority))
    world.uno.on_line(now_s, world.last_line)
    record_line_metrics(world, now_s)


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


def report(world: World) -> SimReport:
    return SimReport(
        world.ambulances, world.false_greens, mean(world.delays) if world.delays else None
    )


# ---------------------------------------------------------------- drawing


def lane_point(lane: Lane, s: float) -> tuple[float, float]:
    return (s, CENTER_PX) if lane is Lane.A else (CENTER_PX, WORLD_PX - s)


def vehicle_rect(v: Vehicle) -> pygame.Rect:
    x, y = lane_point(v.lane, v.s)
    width = ROAD_PX * 0.5
    if v.lane is Lane.A:
        return pygame.Rect(x - VEHICLE_LEN_PX, y - width / 2, VEHICLE_LEN_PX, width)
    return pygame.Rect(x - width / 2, y, width, VEHICLE_LEN_PX)


def draw_roads(surface: pygame.Surface, world: World) -> None:
    surface.fill((70, 120, 70))
    half = ROAD_PX // 2
    pygame.draw.rect(surface, (55, 55, 60), (0, CENTER_PX - half, WORLD_PX, ROAD_PX))
    pygame.draw.rect(surface, (55, 55, 60), (CENTER_PX - half, 0, ROAD_PX, WORLD_PX))
    zone = pygame.Surface((WORLD_PX, WORLD_PX), pygame.SRCALPHA)
    start, length = zone_start(world), STOP_S - zone_start(world)
    pygame.draw.rect(zone, (90, 170, 255, 50), (start, CENTER_PX - half, length, ROAD_PX))
    pygame.draw.rect(
        zone, (90, 170, 255, 50), (CENTER_PX - half, WORLD_PX - STOP_S, ROAD_PX, length)
    )
    surface.blit(zone, (0, 0))
    pygame.draw.line(surface, "white", (STOP_S, CENTER_PX - half), (STOP_S, CENTER_PX + half), 3)
    stop_y = WORLD_PX - STOP_S
    pygame.draw.line(surface, "white", (CENTER_PX - half, stop_y), (CENTER_PX + half, stop_y), 3)


def draw_lights(surface: pygame.Surface, world: World) -> None:
    lights = world.uno.lights
    origins = {
        Lane.A: (STOP_S - 14, CENTER_PX - ROAD_PX // 2 - 50),
        Lane.B: (CENTER_PX + ROAD_PX // 2 + 10, WORLD_PX - STOP_S + 6),
    }
    for lane, (x, y) in origins.items():
        pygame.draw.rect(surface, (20, 20, 20), (x - 2, y - 2, 18, 46), border_radius=4)
        for i, light in enumerate((Light.RED, Light.YELLOW, Light.GREEN)):
            rgb = LIGHT_RGB[light] if lights[lane] is light else (50, 50, 50)
            pygame.draw.circle(surface, rgb, (x + 7, y + 7 + i * 14), 6)


def draw_vehicles(surface: pygame.Surface, world: World, tick: int) -> None:
    for v in world.vehicles:
        rect = vehicle_rect(v)
        pygame.draw.rect(surface, v.colour, rect, border_radius=4)
        if v.ambulance:
            pygame.draw.line(surface, (220, 30, 30), rect.midleft, rect.midright, 3)
            pygame.draw.line(surface, (220, 30, 30), rect.midtop, rect.midbottom, 3)
            flash = (40, 90, 255) if (tick // 5) % 2 else (230, 30, 30)
            pygame.draw.circle(surface, flash, rect.center, 4)


def thumbnail(cache: dict[Path, pygame.Surface], path: Path, size: int) -> pygame.Surface:
    if path not in cache:
        cache[path] = pygame.transform.smoothscale(pygame.image.load(str(path)), (size, size))
    return cache[path]


def draw_panel(
    surface: pygame.Surface,
    world: World,
    font: pygame.font.Font,
    thumbs: dict[Path, pygame.Surface],
) -> None:
    x0 = WORLD_PX + 10
    pygame.draw.rect(surface, (24, 26, 32), (WORLD_PX, 0, PANEL_PX, WORLD_PX))
    y = 10
    for lane, title in ((Lane.A, "Lane A  W->E"), (Lane.B, "Lane B  S->N")):
        surface.blit(font.render(title, True, "white"), (x0, y))
        surface.blit(thumbnail(thumbs, world.camera_image[lane], 96), (x0, y + 20))
        score = world.scores.get(lane)
        tracker = world.decider.trackers[lane]
        lines = [
            "stream lost" if score is None else f"score {score:.2f}",
            f"high frames {tracker.consecutive_high}",
            "CONFIRMED" if tracker.confirmed else "idle",
            f"light {world.uno.lights[lane]}",
        ]
        for i, text in enumerate(lines):
            surface.blit(font.render(text, True, (210, 210, 210)), (x0 + 106, y + 22 + i * 20))
        y += 130
    delay = f"{mean(world.delays):.2f} s" if world.delays else "-"
    info = [
        f"Pi -> Uno: {world.last_line.strip() or '-'}",
        f"Pi heartbeat: {'on' if world.pi_alive else 'OFF'}",
        f"Uno phase: {world.uno.phase.name}",
        f"ambulances seen: {world.ambulances}",
        f"false greens: {world.false_greens}",
        f"mean delay: {delay}",
        "",
        "A/B ambulance  K kill Pi",
        "L lose lane A stream",
        "SPACE pause  ESC quit",
    ]
    for i, text in enumerate(info):
        surface.blit(font.render(text, True, "white"), (x0, y + i * 22))


def draw(
    surface: pygame.Surface,
    world: World,
    tick: int,
    font: pygame.font.Font,
    thumbs: dict[Path, pygame.Surface],
) -> None:
    draw_roads(surface, world)
    draw_lights(surface, world)
    draw_vehicles(surface, world, tick)
    draw_panel(surface, world, font, thumbs)


def capture(surface: pygame.Surface) -> Image.Image:
    image = Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))
    return image.resize((int(image.width * GIF_SCALE), int(image.height * GIF_SCALE)))


# ---------------------------------------------------------------- interaction


def request_ambulance(world: World, lane: Lane) -> None:
    world.pending_ambulances.append(lane)


def kill_pi(world: World) -> None:
    world.pi_alive = False


def toggle_lost_stream(world: World) -> None:
    world.lost_stream_a = not world.lost_stream_a


def toggle_pause(world: World) -> None:
    world.paused = not world.paused


def quit_sim(world: World) -> None:
    world.running = False


KEY_ACTIONS: dict[int, Callable[[World], None]] = {
    pygame.K_a: partial(request_ambulance, lane=Lane.A),
    pygame.K_b: partial(request_ambulance, lane=Lane.B),
    pygame.K_k: kill_pi,
    pygame.K_l: toggle_lost_stream,
    pygame.K_SPACE: toggle_pause,
    pygame.K_ESCAPE: quit_sim,
}


def handle_events(world: World) -> None:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_sim(world)
        elif event.type == pygame.KEYDOWN and event.key in KEY_ACTIONS:
            KEY_ACTIONS[event.key](world)


# ---------------------------------------------------------------- orchestration


def run_simulation(
    config: SimConfig,
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
) -> SimReport:
    world = make_world(config, scorer, ambulance_images, normal_images)
    tick_hz = world.settings.simulation.tick_hz
    drawing = not config.headless or config.gif_path is not None
    frames: list[Image.Image] = []
    if drawing:
        pygame.init()
        size = (WORLD_PX + PANEL_PX, WORLD_PX)
        surface = pygame.Surface(size) if config.headless else pygame.display.set_mode(size)
        if not config.headless:
            pygame.display.set_caption("AmbuGreen 2-lane simulation")
        font, thumbs, clock = pygame.font.SysFont("consolas", 15), {}, pygame.time.Clock()
    tick = 0
    try:
        while world.running and tick < config.duration_s * tick_hz:
            if not config.headless:
                handle_events(world)
            if not world.paused:
                step(world, tick)
                tick += 1
            if drawing:
                draw(surface, world, tick, font, thumbs)
            if config.gif_path is not None and tick % GIF_EVERY_TICKS == 0 and not world.paused:
                frames.append(capture(surface))
            if not config.headless:
                pygame.display.flip()
                clock.tick(tick_hz)
    finally:
        if drawing:
            pygame.quit()
    if config.gif_path is not None and frames:
        duration_ms = round(1000 * GIF_EVERY_TICKS / tick_hz)
        frames[0].save(
            config.gif_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0
        )
    return report(world)
