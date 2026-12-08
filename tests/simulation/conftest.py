from collections.abc import Callable, Iterator
from pathlib import Path

import pygame
import pytest
from PIL import Image


@pytest.fixture
def images(tmp_path: Path) -> tuple[list[Path], list[Path]]:
    paths: dict[str, list[Path]] = {"ambulance": [], "normal": []}
    for label, colour in (("ambulance", "white"), ("normal", "blue")):
        for i in range(3):
            path = tmp_path / f"{label}_{i}.png"
            Image.new("RGB", (16, 16), colour).save(path)
            paths[label].append(path)
    return paths["ambulance"], paths["normal"]


def score_by_name(path: Path) -> float:
    return 0.95 if path.name.startswith("ambulance") else 0.05


@pytest.fixture
def fake_scorer() -> Callable[[Path], float]:
    """A perfect model: ambulance photos score 0.95, normal ones 0.05."""
    return score_by_name


@pytest.fixture
def pygame_ready(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pygame without a window, so drawing tests run anywhere."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    yield
    pygame.quit()
