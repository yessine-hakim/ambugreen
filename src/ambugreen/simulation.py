"""2-lane crossing simulation: drawing, keys and the run loop.

The world logic lives in `sim_world`; this module only shows it and lets a person drive it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pygame
from PIL import Image

from ambugreen.schema import Lane
from ambugreen.sim_draw import PANEL_PX, draw_frame, make_view
from ambugreen.sim_world import WORLD_PX, SimReport, World, make_world, report, step

GIF_EVERY_TICKS = 6
GIF_SCALE = 0.5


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
        view, clock = make_view(), pygame.time.Clock()
    tick = 0
    try:
        while controls.running and tick < config.duration_s * tick_hz:
            if not config.headless:
                handle_events(world, controls)
            if not controls.paused:
                step(world, tick)
                tick += 1
            if drawing:
                view.frame, view.paused = tick, controls.paused
                draw_frame(surface, world, view, tick / tick_hz)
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
