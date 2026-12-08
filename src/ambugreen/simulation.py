"""2-lane crossing simulation: drawing, keys and the run loop.

The world logic lives in `sim_world`; this module only shows it and lets a person drive it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean

import pygame
from PIL import Image

from ambugreen.schema import Lane, Light
from ambugreen.sim_world import (
    CENTER_PX,
    ROAD_PX,
    STOP_S,
    VEHICLE_WIDTH_PX,
    WORLD_PX,
    SimReport,
    Vehicle,
    World,
    make_world,
    report,
    step,
    zone_start,
)

PANEL_PX = 320
GIF_EVERY_TICKS = 6
GIF_SCALE = 0.5

LIGHT_RGB = {Light.RED: (220, 40, 40), Light.YELLOW: (240, 190, 20), Light.GREEN: (40, 200, 70)}


@dataclass(frozen=True, slots=True)
class SimConfig:
    duration_s: float
    headless: bool
    gif_path: Path | None
    seed: int
    ambulance_every_s: float


@dataclass(slots=True)
class Controls:
    paused: bool = False
    running: bool = True


# ---------------------------------------------------------------- drawing


def lane_point(lane: Lane, s: float) -> tuple[float, float]:
    return (s, CENTER_PX) if lane is Lane.A else (CENTER_PX, WORLD_PX - s)


def vehicle_rect(v: Vehicle) -> pygame.Rect:
    x, y = lane_point(v.lane, v.s)
    width = VEHICLE_WIDTH_PX
    if v.lane is Lane.A:
        return pygame.Rect(x - v.length, y - width / 2, v.length, width)
    return pygame.Rect(x - width / 2, y, width, v.length)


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
        f"Uno phase: {world.uno.phase.name}",
        f"ambulances seen: {world.ambulances}",
        f"false greens: {world.false_greens}",
        f"mean delay: {delay}",
        "",
        "A/B ambulance",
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


def request_ambulance(world: World, controls: Controls, lane: Lane) -> None:
    world.pending_ambulances.append(lane)


def toggle_pause(world: World, controls: Controls) -> None:
    controls.paused = not controls.paused


def quit_sim(world: World, controls: Controls) -> None:
    controls.running = False


KEY_ACTIONS: dict[int, Callable[[World, Controls], None]] = {
    pygame.K_a: partial(request_ambulance, lane=Lane.A),
    pygame.K_b: partial(request_ambulance, lane=Lane.B),
    pygame.K_SPACE: toggle_pause,
    pygame.K_ESCAPE: quit_sim,
}


def handle_events(world: World, controls: Controls) -> None:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_sim(world, controls)
        elif event.type == pygame.KEYDOWN and event.key in KEY_ACTIONS:
            KEY_ACTIONS[event.key](world, controls)


# ---------------------------------------------------------------- orchestration


def run_simulation(
    config: SimConfig,
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
) -> SimReport:
    world = make_world(
        scorer, ambulance_images, normal_images, config.seed, config.ambulance_every_s
    )
    controls = Controls()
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
        while controls.running and tick < config.duration_s * tick_hz:
            if not config.headless:
                handle_events(world, controls)
            if not controls.paused:
                step(world, tick)
                tick += 1
            if drawing:
                draw(surface, world, tick, font, thumbs)
            if config.gif_path is not None and tick % GIF_EVERY_TICKS == 0 and not controls.paused:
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
