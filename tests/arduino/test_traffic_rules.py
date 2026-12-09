import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ambugreen.schema import Lane
from ambugreen.settings import get_settings, project_root
from ambugreen.uno import UnoController

pytest.importorskip("ziglang")

SKETCH_DIR = project_root() / "arduino" / "ambugreen"
TICK_MS = 100
MAX_LINE = 63
REAL_LINES = ["HB v=t p=A\n", "HB v=t p=B\n", "HB v=t p=-\r\n", ""]
BAD_LINES = ["HB v=t p=?\n", "noise\n", "\n", "HB v=t p=A extra\n", "HB  v=t p=A\n", "HB v= p=A\n"]
LONG_LINE = "HB v=" + "x" * 80 + " p=A\n"

Steps = list[tuple[int, str]]


@pytest.fixture(scope="session")
def runner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    exe = tmp_path_factory.mktemp("rules") / "rules.exe"
    source = Path(__file__).with_name("rules_runner.cpp")
    command = [sys.executable, "-m", "ziglang", "c++", "-std=c++11", "-Wall", "-Werror"]
    subprocess.run([*command, f"-I{SKETCH_DIR}", "-o", str(exe), str(source)], check=True)
    return exe


def cpp_lights(runner: Path, steps: Steps, offset_ms: int = 0) -> list[str]:
    feed = "".join(f"{(ms + offset_ms) % 2**32} {raw.encode().hex()}\n" for ms, raw in steps)
    return subprocess.run(
        [runner], input=feed, capture_output=True, text=True, check=True
    ).stdout.split()


def python_lights(steps: Steps) -> list[str]:
    uno, result = UnoController(get_settings().uno), []
    for ms, raw in steps:
        if raw and len(raw.rstrip("\r\n")) <= MAX_LINE:
            uno.on_line(ms / 1000, raw)
        uno.update(ms / 1000)
        result.append("".join(uno.lights[lane][0] for lane in Lane))
    return result


def random_steps(seed: int) -> Steps:
    """Three minutes of messages every 0.5 s, with changes, silences and bad lines."""
    rng, steps = random.Random(seed), []
    while len(steps) < 1800:
        pool = REAL_LINES if rng.random() < 0.8 else [*BAD_LINES, LONG_LINE]
        line = rng.choice(pool)
        for _ in range(rng.choice([1, 7, 25, 60, 400])):
            ms = len(steps) * TICK_MS
            steps.append((ms, line if ms % 500 == 0 else ""))
    return steps


@pytest.mark.parametrize("seed", range(20))
def test_sketch_matches_uno_py(runner: Path, seed: int) -> None:
    steps = random_steps(seed)
    assert cpp_lights(runner, steps) == python_lights(steps)


def test_clock_rollover_changes_nothing(runner: Path) -> None:
    steps = random_steps(1)
    assert cpp_lights(runner, steps, offset_ms=2**32 - 60_000) == python_lights(steps)


def test_line_split_across_reads(runner: Path) -> None:
    steps = [(0, "HB v=t"), (100, " p=B\n"), (200, "")]
    assert cpp_lights(runner, steps)[-1] == "YR"  # lane A clears for B


@pytest.mark.parametrize("raw", [*BAD_LINES, LONG_LINE])
def test_bad_line_is_ignored(runner: Path, raw: str) -> None:
    assert cpp_lights(runner, [(0, ""), (100, raw.replace("p=A", "p=B"))])[-1] == "GR"


def test_timings_match_the_settings() -> None:
    header = (SKETCH_DIR / "traffic_rules.h").read_text()
    for name, seconds in get_settings().uno.model_dump().items():
        constant = name.upper().removesuffix("_S") + "_MS"
        found = re.search(rf"{constant} = (\d+);", header)
        assert found is not None and int(found[1]) == seconds * 1000, name
