from collections.abc import Callable
from pathlib import Path

from ambugreen.simulation import SimConfig, run_simulation


def test_headless_run_grants_ambulance_and_no_false_green(
    images: tuple[list[Path], list[Path]], fake_scorer: Callable[[Path], float]
) -> None:
    ambulance_images, normal_images = images
    config = SimConfig(duration_s=60, headless=True, gif_path=None, seed=7, ambulance_every_s=20)
    report = run_simulation(config, fake_scorer, ambulance_images, normal_images)
    assert report.ambulances >= 1
    assert report.false_greens == 0
    assert report.served == report.ambulances
    assert report.mean_delay_s is not None and report.mean_delay_s < 5.0
