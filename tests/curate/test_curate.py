from pathlib import Path

import pytest
from PIL import Image

from ambugreen.curate import curate
from ambugreen.exceptions import DatasetError


@pytest.fixture
def export(tmp_path: Path) -> Path:
    root = tmp_path / "export"
    for name in ("train/Ambulance/1_jpg.jpg", "train/Cars/2_png.jpg"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 20), "white").save(root / name)
    return root


def write_labels(path: Path, rows: list[str]) -> Path:
    path.write_text("source,region,label\n" + "\n".join(rows) + "\n")
    return path


def test_copies_by_label(export: Path, tmp_path: Path) -> None:
    labels = write_labels(
        tmp_path / "labels.csv",
        ["train/Ambulance/1_jpg.jpg,full,ambulance", "train/Cars/2_png.jpg,full,normal"],
    )
    counts = curate(export, labels, tmp_path / "out")
    assert counts == {"ambulance": 1, "normal": 1}
    assert len(list((tmp_path / "out" / "ambulance").iterdir())) == 1
    assert len(list((tmp_path / "out" / "normal").iterdir())) == 1


def test_crops_lane_halves(export: Path, tmp_path: Path) -> None:
    labels = write_labels(
        tmp_path / "labels.csv",
        ["train/Ambulance/1_jpg.jpg,left,ambulance", "train/Ambulance/1_jpg.jpg,right,normal"],
    )
    curate(export, labels, tmp_path / "out")
    (crop,) = (tmp_path / "out" / "ambulance").iterdir()
    assert Image.open(crop).size == (20, 20)


@pytest.mark.parametrize(
    "row", ["train/Cars/2_png.jpg,full,truck", "train/Cars/2_png.jpg,middle,normal"]
)
def test_unknown_label_raises(export: Path, tmp_path: Path, row: str) -> None:
    with pytest.raises(DatasetError):
        curate(export, write_labels(tmp_path / "labels.csv", [row]), tmp_path / "out")


def test_missing_file_raises(export: Path, tmp_path: Path) -> None:
    labels = write_labels(tmp_path / "labels.csv", ["train/Cars/nope.jpg,full,normal"])
    with pytest.raises(DatasetError):
        curate(export, labels, tmp_path / "out")
    assert not (tmp_path / "out").exists()
