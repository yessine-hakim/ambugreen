"""2-lane crossing simulation: run loop, keys and the `python -m ambugreen.simulation` entry point.

The world logic lives in `sim_world`, the scenarios in `sim_scenarios` and the drawing in
`sim_draw`; this module only wires them together and lets a person drive the demo.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pygame
from PIL import Image

from ambugreen.classifier import TfliteClassifier
from ambugreen.schema import Lane
from ambugreen.settings import get_settings, project_root
from ambugreen.sim_draw import PANEL_PX, View, draw_frame, make_view
from ambugreen.sim_scenarios import SCENARIOS
from ambugreen.sim_world import (
    WORLD_PX,
    SimReport,
    World,
    make_world,
    report,
    run_headless,
    scenario_finished,
    step,
)
from ambugreen.split import load_test_split

GIF_EVERY_TICKS = 6
GIF_SCALE = 0.5


@dataclass(frozen=True, slots=True)
class SimConfig:
    duration_s: float
    headless: bool
    gif_path: Path | None
    seed: int
    ambulance_every_s: float
    scenario: int | None = None  # key into SCENARIOS, None = free play


@dataclass(slots=True)
class Controls:
    speed_steps: list[float]
    speed_index: int
    paused: bool = False
    step_once: bool = False
    help_visible: bool = False
    end_card: SimReport | None = None
    running: bool = True

    @property
    def speed(self) -> float:
        return self.speed_steps[self.speed_index]


@dataclass(slots=True)
class Demo:
    """What the keys act on: the world plus everything needed to rebuild it."""

    world: World
    controls: Controls
    config: SimConfig
    scorer: Callable[[Path], float]
    ambulance_images: list[Path]
    normal_images: list[Path]
    scenario_key: int | None = None
    tick: int = 0
    frame: int = 0
    frames: list[Image.Image] = field(default_factory=list)


def new_world(
    config: SimConfig,
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
    scenario_key: int | None,
) -> World:
    scenario = SCENARIOS[scenario_key] if scenario_key is not None else None
    return make_world(
        scorer, ambulance_images, normal_images, config.seed, config.ambulance_every_s, scenario
    )


def build_world(demo: Demo) -> World:
    return new_world(
        demo.config, demo.scorer, demo.ambulance_images, demo.normal_images, demo.scenario_key
    )


def make_demo(
    config: SimConfig,
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
) -> Demo:
    steps = list(get_settings().simulation.speed_steps)
    world = new_world(config, scorer, ambulance_images, normal_images, config.scenario)
    controls = Controls(steps, steps.index(1.0))
    return Demo(world, controls, config, scorer, ambulance_images, normal_images, config.scenario)


def time_limit_s(demo: Demo) -> float:
    scenario = demo.world.scenario
    return scenario.duration_s if scenario is not None else demo.config.duration_s


# ---------------------------------------------------------------- key actions


def request_ambulance(demo: Demo, lane: Lane) -> None:
    demo.world.pending_ambulances.append(lane)


def start_scenario(demo: Demo, key: int | None) -> None:
    demo.scenario_key = key
    reset(demo)


def reset(demo: Demo) -> None:
    demo.world = build_world(demo)
    demo.tick = 0
    demo.controls.end_card = None


def toggle_pause(demo: Demo) -> None:
    demo.controls.paused = not demo.controls.paused


def step_once(demo: Demo) -> None:
    if demo.controls.paused:
        demo.controls.step_once = True


def change_speed(demo: Demo, delta: int) -> None:
    controls = demo.controls
    last = len(controls.speed_steps) - 1
    controls.speed_index = min(last, max(0, controls.speed_index + delta))


def toggle_help(demo: Demo) -> None:
    demo.controls.help_visible = not demo.controls.help_visible


def quit_demo(demo: Demo) -> None:
    demo.controls.running = False


KEY_ACTIONS: dict[int, Callable[[Demo], None]] = {
    pygame.K_a: partial(request_ambulance, lane=Lane.A),
    pygame.K_b: partial(request_ambulance, lane=Lane.B),
    pygame.K_1: partial(start_scenario, key=1),
    pygame.K_2: partial(start_scenario, key=2),
    pygame.K_3: partial(start_scenario, key=3),
    pygame.K_4: partial(start_scenario, key=4),
    pygame.K_SPACE: toggle_pause,
    pygame.K_n: step_once,
    pygame.K_PLUS: partial(change_speed, delta=1),
    pygame.K_EQUALS: partial(change_speed, delta=1),  # + without shift on most layouts
    pygame.K_KP_PLUS: partial(change_speed, delta=1),
    pygame.K_MINUS: partial(change_speed, delta=-1),
    pygame.K_KP_MINUS: partial(change_speed, delta=-1),
    pygame.K_r: reset,
    pygame.K_h: toggle_help,
    pygame.K_ESCAPE: quit_demo,
}


# Keys that start a run: on the end card they do their own job instead of resuming free play.
RUN_KEYS = frozenset({pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_r})


def on_end_card_key(demo: Demo, key: int) -> None:
    if key == pygame.K_ESCAPE:
        quit_demo(demo)
    elif key in RUN_KEYS:
        KEY_ACTIONS[key](demo)
    else:
        start_scenario(demo, None)


def on_key(demo: Demo, key: int) -> None:
    if demo.controls.end_card is not None:
        on_end_card_key(demo, key)
    elif key in KEY_ACTIONS:
        KEY_ACTIONS[key](demo)


def handle_events(demo: Demo) -> None:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_demo(demo)
        elif event.type == pygame.KEYDOWN:
            on_key(demo, event.key)


# ---------------------------------------------------------------- run loop


def ticks_due(speed: float, frame: int) -> int:
    """World ticks to run this display frame: below x1 some frames run none."""
    if speed < 1:
        return 1 if frame % round(1 / speed) == 0 else 0
    return int(speed)


def advance(demo: Demo, ticks: int) -> bool:
    """Run up to `ticks` world steps; return True once the run or scenario is over."""
    hz = demo.world.settings.simulation.tick_hz
    for _ in range(ticks):
        step(demo.world, demo.tick)
        demo.tick += 1
        if scenario_finished(demo.world) or demo.tick >= time_limit_s(demo) * hz:
            return True
    return False


def ticks_this_frame(demo: Demo) -> int:
    controls = demo.controls
    if controls.end_card is not None:
        return 0
    if controls.paused:
        due, controls.step_once = int(controls.step_once), False
        return due
    return ticks_due(controls.speed, demo.frame)


def sync_view(view: View, demo: Demo) -> None:
    controls = demo.controls
    view.frame, view.speed, view.paused = demo.frame, controls.speed, controls.paused
    view.help_visible, view.end_card = controls.help_visible, controls.end_card
    view.scenario_name = demo.world.scenario.name if demo.world.scenario else None


def capture(surface: pygame.Surface) -> Image.Image:
    image = Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))
    return image.resize((int(image.width * GIF_SCALE), int(image.height * GIF_SCALE)))


def run_frames(demo: Demo, surface: pygame.Surface, interactive: bool) -> None:
    """Draw loop shared by the window and the headless GIF recording."""
    view, clock = make_view(), pygame.time.Clock()
    hz = demo.world.settings.simulation.tick_hz
    while demo.controls.running:
        if interactive:
            handle_events(demo)
        if advance(demo, ticks_this_frame(demo)):
            if not interactive:
                return
            demo.controls.end_card = report(demo.world)
        sync_view(view, demo)
        draw_frame(surface, demo.world, view, demo.tick / hz)
        if demo.config.gif_path is not None and demo.frame % GIF_EVERY_TICKS == 0:
            demo.frames.append(capture(surface))
        demo.frame += 1
        if interactive:
            pygame.display.flip()
            clock.tick(hz)


def save_gif(demo: Demo) -> None:
    if demo.config.gif_path is None or not demo.frames:
        return
    hz = demo.world.settings.simulation.tick_hz
    duration_ms = round(1000 * GIF_EVERY_TICKS / hz)
    first, *rest = demo.frames
    first.save(
        demo.config.gif_path, save_all=True, append_images=rest, duration=duration_ms, loop=0
    )


def run_simulation(
    config: SimConfig,
    scorer: Callable[[Path], float],
    ambulance_images: list[Path],
    normal_images: list[Path],
) -> SimReport:
    demo = make_demo(config, scorer, ambulance_images, normal_images)
    if config.headless and config.gif_path is None:
        return run_headless(demo.world, time_limit_s(demo))
    pygame.init()
    try:
        size = (WORLD_PX + PANEL_PX, WORLD_PX)
        if config.headless:
            surface = pygame.Surface(size)
        else:
            surface = pygame.display.set_mode(size)
            pygame.display.set_caption("AmbuGreen: ambulance priority at a 2-lane crossing")
        run_frames(demo, surface, interactive=not config.headless)
    finally:
        pygame.quit()
    save_gif(demo)
    return report(demo.world)


# ---------------------------------------------------------------- entry point


class CachedScorer:
    """Scores each photo once with the int8 model, across resets."""

    def __init__(self, classifier: TfliteClassifier) -> None:
        self.classifier = classifier
        self.scores: dict[Path, float] = {}

    def __call__(self, path: Path) -> float:
        if path not in self.scores:
            self.scores[path] = self.classifier.score(Image.open(path))
        return self.scores[path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AmbuGreen 2-lane crossing demo")
    parser.add_argument("--scenario", type=int, choices=sorted(SCENARIOS), default=None)
    args = parser.parse_args(argv)
    settings, root = get_settings(), project_root()
    scorer = CachedScorer(
        TfliteClassifier(root / settings.model.tflite_path, settings.model.num_threads)
    )
    data = settings.data
    split = load_test_split(
        root / data.dataset_dir, settings.model.seed, data.split_folds, data.test_folds
    )
    sim = settings.simulation
    config = SimConfig(
        sim.demo_duration_s, False, None, sim.demo_seed, sim.demo_ambulance_every_s, args.scenario
    )
    print(run_simulation(config, scorer, split.ambulance, split.normal))


if __name__ == "__main__":
    main()
