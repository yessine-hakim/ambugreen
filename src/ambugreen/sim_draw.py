"""Pygame drawing of the simulation: a top-down city crossing, detailed cars, the info panel, the
caption bar, the help overlay and the end card. Pure presentation: it reads the world, never
changes it."""

from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import pygame

from ambugreen.schema import Lane, Light, VehicleKind
from ambugreen.sim_caption import caption
from ambugreen.sim_scenarios import SCENARIOS
from ambugreen.sim_world import (
    CENTER_X,
    CENTER_Y,
    KIND_LENGTH_PX,
    ROAD_PX,
    STOP_S,
    VEHICLE_WIDTH_PX,
    WORLD_PX,
    SimReport,
    Vehicle,
    World,
    model_tally,
    zone_start,
)

PANEL_PX = 320
SHADOW_PX = 4
HALF_ROAD = ROAD_PX // 2
LANE_OFFSET_PX = ROAD_PX // 4  # vehicles keep to the right-hand half of their road
SIDEWALK_PX = 16
THUMB_PX = 112

GRASS = (111, 143, 90)
ASPHALT = (60, 61, 66)
KERB = (189, 189, 189)
SIDEWALK = (201, 197, 188)
PAINT = (236, 236, 236)
WINDOW = (29, 42, 54)
HEADLIGHT = (255, 246, 200)
TAIL_OFF = (140, 24, 24)
TAIL_ON = (255, 52, 52)
SIREN_RED = (255, 43, 43)
SIREN_BLUE = (43, 91, 255)
PANEL_BG = (243, 241, 236)
INK = (34, 34, 34)
MUTED = (110, 110, 110)
LIGHT_RGB = {Light.RED: (230, 51, 51), Light.YELLOW: (245, 190, 30), Light.GREEN: (46, 204, 85)}
LAMP_OFF = (51, 51, 51)
BOX_WATCHING = (90, 170, 255)
BOX_CONFIRMED = (255, 60, 60)
BOX_COOLING = (170, 170, 170)
SCENARIO_KEYS_Y = 578  # below the stats, at the foot of the panel


def scenario_keys() -> list[tuple[str, str]]:
    """(key, scenario name) pairs, in key order, for the panel and the help card."""
    return [(str(key), SCENARIOS[key].name) for key in sorted(SCENARIOS)]


KEY_HELP: list[tuple[str, str]] = [
    ("A / B", "send an ambulance down lane A / B"),
    *scenario_keys(),
    ("SPACE", "pause"),
    ("N", "step one tick while paused"),
    ("+ / -", "speed x0.5, x1, x2, x4"),
    ("R", "reset"),
    ("H", "show / hide this help"),
    ("ESC", "quit"),
]


@dataclass(frozen=True, slots=True)
class CarShape:
    """Top-down layout of one vehicle kind, as fractions of its length (nose at 0)."""

    windshield: tuple[float, float]  # (top, height)
    roof: tuple[float, float]
    rear_window: tuple[float, float]  # height 0 = none
    sign: bool = False  # taxi roof sign
    cross: bool = False  # ambulance roof cross
    light_bar: bool = False  # ambulance siren bar


CAR_SHAPES: dict[VehicleKind, CarShape] = {
    VehicleKind.SEDAN: CarShape((0.20, 0.17), (0.38, 0.30), (0.70, 0.11)),
    VehicleKind.HATCHBACK: CarShape((0.20, 0.20), (0.42, 0.42), (0.0, 0.0)),
    VehicleKind.TAXI: CarShape((0.20, 0.17), (0.38, 0.30), (0.70, 0.11), sign=True),
    VehicleKind.VAN: CarShape((0.09, 0.13), (0.25, 0.68), (0.0, 0.0)),
    VehicleKind.AMBULANCE: CarShape(
        (0.09, 0.13), (0.33, 0.60), (0.0, 0.0), cross=True, light_bar=True
    ),
}


@dataclass(slots=True)
class View:
    """Everything drawing needs besides the world: fonts, caches and what the controls show."""

    font: pygame.font.Font
    big_font: pygame.font.Font
    mono_font: pygame.font.Font
    thumbs: dict[Path, pygame.Surface] = field(default_factory=dict)
    sprites: dict[tuple, pygame.Surface] = field(default_factory=dict)
    background: pygame.Surface | None = None
    frame: int = 0
    speed: float = 1.0
    paused: bool = False
    scenario_name: str | None = None
    help_visible: bool = False
    end_card: SimReport | None = None


def make_view() -> View:
    # SysFont falls back to Pygame's default font when Segoe UI or Consolas is missing
    return View(
        font=pygame.font.SysFont("segoeui", 15),
        big_font=pygame.font.SysFont("segoeui", 22, bold=True),
        mono_font=pygame.font.SysFont("consolas", 14),
    )


def soft_shadow(surface: pygame.Surface, rect: pygame.Rect, alpha: int, radius: int) -> None:
    """Blend a dark rounded rectangle (pygame.draw would write the alpha instead of blending)."""
    shadow = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(shadow, (0, 0, 0, alpha), shadow.get_rect(), border_radius=radius)
    surface.blit(shadow, rect.topleft)


def shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (int(rgb[0] * factor), int(rgb[1] * factor), int(rgb[2] * factor))


# ---------------------------------------------------------------- vehicles


def band(length: int, span: tuple[float, float]) -> tuple[int, int]:
    return round(span[0] * length), round(span[1] * length)


def paint_vehicle(
    kind: VehicleKind, colour: tuple[int, int, int], braking: bool, flash_on: bool
) -> pygame.Surface:
    """Upright sprite (nose up) with a drop shadow to the lower right."""
    shape, length, width = CAR_SHAPES[kind], KIND_LENGTH_PX[kind], VEHICLE_WIDTH_PX
    sprite = pygame.Surface((width + SHADOW_PX, length + SHADOW_PX), pygame.SRCALPHA)
    body = pygame.Rect(2, 0, width - 4, length)  # 2 px each side left for the mirrors
    pygame.draw.rect(sprite, (0, 0, 0, 90), body.move(SHADOW_PX, SHADOW_PX), border_radius=7)
    pygame.draw.rect(sprite, colour, body, border_radius=7)
    top, height = band(length, shape.windshield)
    pygame.draw.rect(sprite, colour, (0, top + height // 2, 3, 5), border_radius=1)  # mirrors
    pygame.draw.rect(sprite, colour, (width - 3, top + height // 2, 3, 5), border_radius=1)
    pygame.draw.rect(sprite, WINDOW, (6, top, width - 12, height), border_radius=3)
    roof_top, roof_h = band(length, shape.roof)
    roof = pygame.Rect(6, roof_top, width - 12, roof_h)
    pygame.draw.rect(sprite, shade(colour, 0.88), roof, border_radius=4)
    rear_top, rear_h = band(length, shape.rear_window)
    if rear_h:
        pygame.draw.rect(sprite, WINDOW, (7, rear_top, width - 14, rear_h), border_radius=2)
    if shape.sign:
        pygame.draw.rect(sprite, INK, roof.inflate(-10, -roof_h + 7), border_radius=2)
    if shape.cross:
        paint_cross(sprite, roof)
    if shape.light_bar:
        paint_light_bar(sprite, roof.top - 7, width, flash_on)
    for x in (4, width - 4 - 6):
        pygame.draw.rect(sprite, HEADLIGHT, (x, 2, 6, 4), border_radius=2)
        tail = TAIL_ON if braking else TAIL_OFF
        pygame.draw.rect(sprite, tail, (x, length - 5, 6, 3 if not braking else 4), border_radius=1)
    return sprite


def paint_cross(sprite: pygame.Surface, roof: pygame.Rect) -> None:
    red = (210, 34, 34)
    pygame.draw.rect(sprite, red, roof, width=2, border_radius=4)
    arm = min(roof.width, roof.height) - 8
    pygame.draw.rect(
        sprite, red, pygame.Rect(0, 0, arm, 5).move(roof.centerx - arm // 2, roof.centery - 2)
    )
    pygame.draw.rect(
        sprite, red, pygame.Rect(0, 0, 5, arm).move(roof.centerx - 2, roof.centery - arm // 2)
    )


def paint_light_bar(sprite: pygame.Surface, y: int, width: int, flash_on: bool) -> None:
    left, right = (SIREN_RED, SIREN_BLUE) if flash_on else (SIREN_BLUE, SIREN_RED)
    half = (width - 12) // 2
    pygame.draw.rect(sprite, left, (6, y, half, 5), border_radius=2)
    pygame.draw.rect(sprite, right, (6 + half, y, half, 5), border_radius=2)


def vehicle_sprite(view: View, v: Vehicle) -> pygame.Surface:
    flash_on = v.ambulance and (view.frame // 8) % 2 == 0
    key = (v.kind, v.colour, v.braking, flash_on, v.lane)
    if key not in view.sprites:
        sprite = paint_vehicle(v.kind, v.colour, v.braking, flash_on)
        # lane A drives east: turn the nose-up sprite clockwise
        view.sprites[key] = pygame.transform.rotate(sprite, -90) if v.lane is Lane.A else sprite
    return view.sprites[key]


def vehicle_topleft(v: Vehicle) -> tuple[float, float]:
    half_w = VEHICLE_WIDTH_PX / 2
    if v.lane is Lane.A:  # front bumper at x = s
        return v.s - v.length, CENTER_Y + LANE_OFFSET_PX - half_w
    return CENTER_X + LANE_OFFSET_PX - half_w, WORLD_PX - v.s  # front bumper at y = WORLD - s


def vehicle_centre(v: Vehicle) -> tuple[float, float]:
    x, y = vehicle_topleft(v)
    if v.lane is Lane.A:
        return x + v.length / 2, y + VEHICLE_WIDTH_PX / 2
    return x + VEHICLE_WIDTH_PX / 2, y + v.length / 2


def draw_siren_ring(surface: pygame.Surface, v: Vehicle, frame: int) -> None:
    phase = (frame % 30) / 30  # one pulse per second at 30 fps
    radius = int(v.length * (0.6 + 0.5 * phase))
    ring = pygame.Surface((2 * radius + 4, 2 * radius + 4), pygame.SRCALPHA)
    pygame.draw.circle(
        ring, (255, 60, 60, int(170 * (1 - phase))), (radius + 2, radius + 2), radius, 3
    )
    cx, cy = vehicle_centre(v)
    surface.blit(ring, (cx - radius - 2, cy - radius - 2))


def draw_vehicles(surface: pygame.Surface, world: World, view: View) -> None:
    for v in world.vehicles:
        if v.ambulance:
            draw_siren_ring(surface, v, view.frame)
        surface.blit(vehicle_sprite(view, v), vehicle_topleft(v))


# ---------------------------------------------------------------- scene


def city_blocks() -> list[pygame.Rect]:
    """The four city blocks in the corner between the two approach roads."""
    inner = HALF_ROAD + SIDEWALK_PX
    size = (CENTER_X - inner) // 2
    top = CENTER_Y + inner
    return [pygame.Rect(x, y, size, size) for x in (0, size) for y in (top, top + size)]


def draw_block(surface: pygame.Surface, block: pygame.Rect, index: int) -> None:
    walls = [(185, 178, 163), (167, 185, 196), (196, 170, 150), (176, 186, 160)][index]
    building = block.inflate(-block.width * 0.35, -block.height * 0.35)
    building.topleft = (block.x + 26, block.y + 26)
    soft_shadow(surface, building.move(6, 8), 70, 4)
    pygame.draw.rect(surface, walls, building, border_radius=4)
    pygame.draw.rect(surface, shade(walls, 1.12), building.inflate(-14, -14), border_radius=3)
    pygame.draw.rect(surface, shade(walls, 0.85), building.inflate(-60, -60), border_radius=2)
    for i in range(3):  # a row of trees along the free edge of the block
        x = block.x + 40 + i * 80
        y = block.bottom - 34
        pygame.draw.circle(surface, (63, 102, 54), (x + 3, y + 4), 17)
        pygame.draw.circle(surface, (78, 128, 64), (x, y), 17)
        pygame.draw.circle(surface, (96, 150, 78), (x - 5, y - 5), 8)


def draw_roads(surface: pygame.Surface) -> None:
    walk = HALF_ROAD + SIDEWALK_PX
    pygame.draw.rect(surface, SIDEWALK, (0, CENTER_Y - walk, WORLD_PX, 2 * walk))
    pygame.draw.rect(surface, SIDEWALK, (CENTER_X - walk, 0, 2 * walk, WORLD_PX))
    pygame.draw.rect(surface, ASPHALT, (0, CENTER_Y - HALF_ROAD, WORLD_PX, ROAD_PX))
    pygame.draw.rect(surface, ASPHALT, (CENTER_X - HALF_ROAD, 0, ROAD_PX, WORLD_PX))
    for side in (-HALF_ROAD - 2, HALF_ROAD):  # kerbs, cut at the crossing
        for start, end in ((0, CENTER_X - HALF_ROAD), (CENTER_X + HALF_ROAD, WORLD_PX)):
            pygame.draw.rect(surface, KERB, (start, CENTER_Y + side, end - start, 2))
        for start, end in ((0, CENTER_Y - HALF_ROAD), (CENTER_Y + HALF_ROAD, WORLD_PX)):
            pygame.draw.rect(surface, KERB, (CENTER_X + side, start, 2, end - start))
    for start in range(0, WORLD_PX, 36):  # dashed centre lines outside the crossing box
        if abs(start + 9 - CENTER_X) > HALF_ROAD + 30:
            pygame.draw.rect(surface, PAINT, (start, CENTER_Y - 1, 18, 2))
        if abs(start + 9 - CENTER_Y) > HALF_ROAD + 30:
            pygame.draw.rect(surface, PAINT, (CENTER_X - 1, start, 2, 18))


def draw_crosswalks(surface: pygame.Surface) -> None:
    gap = HALF_ROAD + 3  # the crosswalk sits just outside the crossing box
    depth = 15
    for i in range(7):
        offset = 3 + i * 10 - HALF_ROAD
        x, y = CENTER_X + offset, CENTER_Y + offset
        pygame.draw.rect(surface, PAINT, (CENTER_X - gap - depth, y, depth, 5))  # west
        pygame.draw.rect(surface, PAINT, (CENTER_X + gap, y, depth, 5))  # east
        pygame.draw.rect(surface, PAINT, (x, CENTER_Y - gap - depth, 5, depth))  # north
        pygame.draw.rect(surface, PAINT, (x, CENTER_Y + gap, 5, depth))  # south


def camera_box(world: World, lane: Lane) -> pygame.Rect:
    """The stretch of road the lane's camera sees, up to the stop line."""
    start = round(zone_start(world))
    length = STOP_S - start
    if lane is Lane.A:
        return pygame.Rect(start, CENTER_Y, length, HALF_ROAD)
    return pygame.Rect(CENTER_X, WORLD_PX - STOP_S, HALF_ROAD, length)


def draw_stop_lines_and_zones(surface: pygame.Surface, world: World) -> None:
    for lane in Lane:
        box = camera_box(world, lane)
        tint = pygame.Surface(box.size, pygame.SRCALPHA)
        tint.fill((*BOX_WATCHING, 45))
        surface.blit(tint, box)
    pygame.draw.rect(surface, PAINT, (STOP_S, CENTER_Y, 4, HALF_ROAD))
    pygame.draw.rect(surface, PAINT, (CENTER_X, WORLD_PX - STOP_S - 4, HALF_ROAD, 4))


def camera_box_colour(world: World, lane: Lane, now_s: float) -> tuple[int, int, int]:
    tracker = world.decider.trackers[lane]
    if tracker.confirmed:
        return BOX_CONFIRMED
    return BOX_COOLING if tracker.cooldown_until > now_s else BOX_WATCHING


def draw_camera_boxes(surface: pygame.Surface, world: World, view: View, now_s: float) -> None:
    for lane in Lane:
        box, colour = camera_box(world, lane), camera_box_colour(world, lane, now_s)
        pygame.draw.rect(surface, colour, box, width=3)
        text = view.font.render(f"Camera {lane} view", True, (255, 255, 255))
        plate = text.get_rect().inflate(12, 4)
        if lane is Lane.A:  # on the grass, clear of the road
            plate.midtop = (box.centerx, box.bottom + SIDEWALK_PX + 4)
        else:
            plate.midright = (box.left - HALF_ROAD - SIDEWALK_PX - 4, box.centery)
        soft_shadow(surface, plate, 170, 4)
        surface.blit(text, text.get_rect(center=plate.center))


def make_background(world: World) -> pygame.Surface:
    background = pygame.Surface((WORLD_PX, WORLD_PX))
    background.fill(GRASS)
    for index, block in enumerate(city_blocks()):
        draw_block(background, block, index)
    draw_roads(background)
    draw_crosswalks(background)
    draw_stop_lines_and_zones(background, world)
    return background


def draw_light(surface: pygame.Surface, origin: tuple[int, int], lit: Light) -> None:
    x, y = origin
    soft_shadow(surface, pygame.Rect(x + 3, y + 3, 20, 54), 80, 5)
    pygame.draw.rect(surface, (17, 17, 17), (x, y, 20, 54), border_radius=5)
    for i, light in enumerate((Light.RED, Light.YELLOW, Light.GREEN)):
        centre = (x + 10, y + 10 + i * 17)
        if light is lit:
            halo = pygame.Surface((40, 40), pygame.SRCALPHA)
            pygame.draw.circle(halo, (*LIGHT_RGB[light], 70), (20, 20), 16)
            surface.blit(halo, (centre[0] - 20, centre[1] - 20))
        pygame.draw.circle(surface, LIGHT_RGB[light] if light is lit else LAMP_OFF, centre, 7)


def draw_lights(surface: pygame.Surface, world: World) -> None:
    lights = world.uno.lights
    # each light stands on the sidewalk to the driver's right, just before the stop line
    draw_light(surface, (STOP_S - 26, CENTER_Y + HALF_ROAD + 4), lights[Lane.A])
    draw_light(surface, (CENTER_X + HALF_ROAD + 4, WORLD_PX - STOP_S + 6), lights[Lane.B])


def draw_caption_bar(surface: pygame.Surface, world: World, view: View, now_s: float) -> None:
    text = view.font.render(caption(world, now_s), True, (255, 255, 255))
    bar = pygame.Surface((CENTER_X - HALF_ROAD - 30, 36), pygame.SRCALPHA)  # above lane A's road
    pygame.draw.rect(bar, (0, 0, 0, 170), bar.get_rect(), border_radius=6)
    bar.blit(text, (14, (36 - text.get_height()) // 2))
    surface.blit(bar, (10, 6))


# ---------------------------------------------------------------- panel


def thumbnail(view: View, path: Path) -> pygame.Surface:
    if path not in view.thumbs:
        image = pygame.image.load(str(path))
        view.thumbs[path] = pygame.transform.smoothscale(image, (THUMB_PX, THUMB_PX))
    return view.thumbs[path]


def tracker_state(world: World, lane: Lane, now_s: float) -> str:
    tracker = world.decider.trackers[lane]
    if tracker.confirmed:
        return "CONFIRMED"
    if tracker.cooldown_until > now_s:
        return f"cool-down {tracker.cooldown_until - now_s:.0f} s"
    return f"confirm {tracker.consecutive_high}/{world.settings.decision.confirm_frames}"


def draw_lane_card(
    surface: pygame.Surface, world: World, view: View, lane: Lane, y: int, now_s: float
) -> None:
    x0 = WORLD_PX + 16
    title = "Lane A camera  (west to east)" if lane is Lane.A else "Lane B camera  (south to north)"
    surface.blit(view.font.render(title, True, INK), (x0, y))
    photo = pygame.Rect(x0, y + 24, THUMB_PX, THUMB_PX)
    surface.blit(thumbnail(view, world.camera_image[lane]), photo)
    pygame.draw.rect(surface, INK, photo, width=1)
    tag = view.mono_font.render("● CAM", True, (255, 90, 90))
    plate = pygame.Rect(photo.x + 3, photo.y + 3, tag.get_width() + 8, tag.get_height() + 2)
    soft_shadow(surface, plate, 170, 3)
    surface.blit(tag, (plate.x + 4, plate.y + 1))
    score = world.scores.get(lane) or 0.0
    is_ambulance = score >= world.settings.decision.trigger_threshold
    label = f"ambulance {score:.0%}" if is_ambulance else f"normal {1 - score:.0%}"
    colour = (200, 34, 34) if is_ambulance else (34, 140, 80)
    tx = photo.right + 12
    surface.blit(view.font.render(label, True, colour), (tx, y + 28))
    bar = pygame.Rect(tx, y + 52, PANEL_PX - (tx - WORLD_PX) - 16, 8)
    shown = score if is_ambulance else 1 - score  # the bar shows the same % as the label
    fill = pygame.Rect(bar.x, bar.y, round(bar.width * shown), bar.height)
    pygame.draw.rect(surface, (221, 221, 221), bar, border_radius=4)
    pygame.draw.rect(surface, colour, fill, border_radius=4)
    surface.blit(view.font.render(tracker_state(world, lane, now_s), True, MUTED), (tx, y + 70))
    lit = world.uno.lights[lane]
    pygame.draw.circle(surface, LIGHT_RGB[lit], (tx + 6, y + 108), 6)
    surface.blit(view.font.render(f"light {lit.lower()}", True, INK), (tx + 18, y + 98))


def stat_lines(world: World, view: View) -> list[str]:
    delay = f"{mean(world.delays):.1f} s" if world.delays else "-"
    hits, misses = model_tally(world)
    speed = f"x{view.speed:g}" + ("  PAUSED" if view.paused else "")
    return [
        f"Scenario: {view.scenario_name or 'Free play'}",
        f"Speed: {speed}",
        f"Ambulances given priority: {len(world.delays)} of {world.ambulances}",
        f"Mean wait for green: {delay}",
        f"False greens: {world.false_greens}",
        f"Model on test photos: {hits} right, {misses} wrong",
    ]


def draw_panel(surface: pygame.Surface, world: World, view: View, now_s: float) -> None:
    pygame.draw.rect(surface, PANEL_BG, (WORLD_PX, 0, PANEL_PX, WORLD_PX))
    pygame.draw.line(surface, (214, 210, 200), (WORLD_PX, 0), (WORLD_PX, WORLD_PX), 2)
    draw_lane_card(surface, world, view, Lane.A, 16, now_s)
    draw_lane_card(surface, world, view, Lane.B, 176, now_s)
    x0, y = WORLD_PX + 16, 340
    surface.blit(view.font.render("Pi -> Uno serial line", True, MUTED), (x0, y))
    line = view.mono_font.render(world.last_line.strip() or "-", True, INK)
    surface.blit(line, (x0, y + 22))
    surface.blit(view.font.render(f"Uno phase: {world.uno.phase.name}", True, INK), (x0, y + 48))
    for i, text in enumerate(stat_lines(world, view)):
        surface.blit(view.font.render(text, True, INK), (x0, y + 84 + i * 22))
    surface.blit(
        view.font.render("Scenario keys      H: all keys", True, MUTED), (x0, SCENARIO_KEYS_Y)
    )
    for i, (key, name) in enumerate(scenario_keys()):
        row = SCENARIO_KEYS_Y + 22 + i * 20
        surface.blit(view.mono_font.render(key, True, INK), (x0, row + 1))
        surface.blit(view.font.render(name, True, INK), (x0 + 22, row))


# ---------------------------------------------------------------- overlays


def dim(surface: pygame.Surface) -> None:
    shadow = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    shadow.fill((0, 0, 0, 150))
    surface.blit(shadow, (0, 0))


def card(surface: pygame.Surface, width: int, height: int) -> pygame.Rect:
    rect = pygame.Rect(0, 0, width, height)
    rect.center = surface.get_rect().center
    pygame.draw.rect(surface, (255, 255, 255), rect, border_radius=10)
    return rect


def draw_help(surface: pygame.Surface, view: View) -> None:
    dim(surface)
    rect = card(surface, 460, 80 + 30 * len(KEY_HELP))
    surface.blit(view.big_font.render("Keys", True, INK), (rect.x + 24, rect.y + 18))
    for i, (key, action) in enumerate(KEY_HELP):
        y = rect.y + 60 + i * 30
        surface.blit(view.mono_font.render(key, True, INK), (rect.x + 24, y + 2))
        surface.blit(view.font.render(action, True, INK), (rect.x + 120, y))


def draw_end_card(surface: pygame.Surface, view: View, result: SimReport) -> None:
    dim(surface)
    rect = card(surface, 420, 270)
    title = f"{view.scenario_name} finished" if view.scenario_name else "Run finished"
    surface.blit(view.big_font.render(title, True, INK), (rect.x + 24, rect.y + 18))
    delay = f"{result.mean_delay_s:.1f} s" if result.mean_delay_s is not None else "-"
    rows = [
        f"Ambulances given priority: {result.served} of {result.ambulances}",
        f"Mean wait for green: {delay}",
        f"False greens: {result.false_greens}",
        f"Model on test photos: {result.hits} right, {result.misses} wrong",
    ]
    for i, text in enumerate(rows):
        surface.blit(view.font.render(text, True, INK), (rect.x + 24, rect.y + 70 + i * 30))
    hint = view.font.render("any key: continue    ESC: quit", True, MUTED)
    surface.blit(hint, (rect.x + 24, rect.bottom - 40))


def draw_frame(surface: pygame.Surface, world: World, view: View, now_s: float) -> None:
    if view.background is None:
        view.background = make_background(world)
    surface.blit(view.background, (0, 0))
    draw_lights(surface, world)
    draw_camera_boxes(surface, world, view, now_s)
    draw_vehicles(surface, world, view)
    draw_caption_bar(surface, world, view, now_s)
    draw_panel(surface, world, view, now_s)
    if view.help_visible:
        draw_help(surface, view)
    if view.end_card is not None:
        draw_end_card(surface, view, view.end_card)
