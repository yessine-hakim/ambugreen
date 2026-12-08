"""One plain-words sentence describing what the crossing is doing, for the jury."""

from collections.abc import Callable

from ambugreen.schema import Lane
from ambugreen.sim_world import World, in_zone
from ambugreen.uno import Phase


def ambulance_lane(world: World) -> Lane | None:
    """Lane of the first ambulance currently inside a camera zone."""
    for v in world.vehicles:
        if v.ambulance and in_zone(world, v):
            return v.lane
    return None


def cooling_lane(world: World, now_s: float) -> Lane | None:
    lane = ambulance_lane(world)
    if lane is not None and world.decider.trackers[lane].cooldown_until > now_s:
        return lane
    return None


def in_phase(world: World, *phases: Phase) -> bool:
    return world.uno.phase in phases


def is_prio_green(world: World, now_s: float) -> bool:
    return in_phase(world, Phase.PRIO_GREEN)


def is_clearing(world: World, now_s: float) -> bool:
    return in_phase(world, Phase.PRIO_CLEARING)


def is_prio_all_red(world: World, now_s: float) -> bool:
    return in_phase(world, Phase.PRIO_ALL_RED)


def is_exiting(world: World, now_s: float) -> bool:
    return in_phase(world, Phase.PRIO_EXIT_YELLOW, Phase.PRIO_EXIT_ALL_RED)


def is_cooling(world: World, now_s: float) -> bool:
    return cooling_lane(world, now_s) is not None


def is_seeing(world: World, now_s: float) -> bool:
    return ambulance_lane(world) is not None


def always(world: World, now_s: float) -> bool:
    return True


def say_prio_green(world: World, now_s: float) -> str:
    return f"Lane {world.uno.lane} is green for the ambulance"


def say_clearing(world: World, now_s: float) -> str:
    # during clearing the Uno's lane is the one turning yellow, prio_lane the one being served
    return f"Pi confirmed lane {world.uno.prio_lane}: clearing lane {world.uno.lane} (yellow)"


def say_prio_all_red(world: World, now_s: float) -> str:
    return f"All red: the crossing empties before lane {world.uno.lane} turns green"


def say_exiting(world: World, now_s: float) -> str:
    # also reached when the 30 s cap expires or the request drops, so claim nothing about the ambulance
    return "Priority over: back to the normal cycle"


def say_cooling(world: World, now_s: float) -> str:
    lane = cooling_lane(world, now_s)
    left = world.decider.trackers[lane].cooldown_until - now_s
    return f"Lane {lane} ambulance waits: cool-down, {left:.0f} s left"


def say_seeing(world: World, now_s: float) -> str:
    lane = ambulance_lane(world)
    score = world.scores.get(lane) or 0.0
    seen = world.decider.trackers[lane].consecutive_high
    needed = world.settings.decision.confirm_frames
    return f"Camera {lane} sees an ambulance ({score:.0%}), confirming {seen}/{needed}"


def say_normal(world: World, now_s: float) -> str:
    lane = world.uno.lane
    return f"Normal cycle: lane {lane} {world.uno.lights[lane].lower()}"


# First matching rule wins; priority phases outrank what the cameras see.
CAPTION_RULES: list[tuple[Callable[[World, float], bool], Callable[[World, float], str]]] = [
    (is_prio_green, say_prio_green),
    (is_clearing, say_clearing),
    (is_prio_all_red, say_prio_all_red),
    (is_exiting, say_exiting),
    (is_cooling, say_cooling),
    (is_seeing, say_seeing),
    (always, say_normal),
]


def caption(world: World, now_s: float) -> str:
    for matches, say in CAPTION_RULES:
        if matches(world, now_s):
            return say(world, now_s)
    return say_normal(world, now_s)
