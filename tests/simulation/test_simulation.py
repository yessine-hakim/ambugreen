from pathlib import Path

import pytest
from PIL import Image

from ambugreen.simulation import SimConfig, run_simulation


@pytest.fixture
def images(tmp_path: Path) -> tuple[list[Path], list[Path]]:
    paths = {"ambulance": [], "normal": []}
    for label, colour in (("ambulance", "white"), ("normal", "blue")):
        for i in range(3):
            path = tmp_path / f"{label}_{i}.png"
            Image.new("RGB", (16, 16), colour).save(path)
            paths[label].append(path)
    return paths["ambulance"], paths["normal"]


def fake_scorer(path: Path) -> float:
    return 0.95 if path.name.startswith("ambulance") else 0.05


def test_headless_run_grants_ambulance_and_no_false_green(
    images: tuple[list[Path], list[Path]],
) -> None:
    ambulance_images, normal_images = images
    config = SimConfig(duration_s=60, headless=True, gif_path=None, seed=7, ambulance_every_s=20)
    report = run_simulation(config, fake_scorer, ambulance_images, normal_images)
    assert report.ambulances >= 1
    assert report.false_greens == 0
    assert report.mean_delay_s is not None and report.mean_delay_s < 1.0
