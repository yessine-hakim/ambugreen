"""Copy the re-labelled Smart Traffic light images into data/maquette/<label>/.

labels.csv columns: source (relative to the export root), region (full | left | right), label.
A left/right region keeps that half of a 2-lane photo: each camera only sees its own lane.
Rows not listed in labels.csv are dropped.
"""

import csv
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ambugreen.exceptions import DatasetError

LABELS = ("ambulance", "normal")
REGIONS = ("full", "left", "right")


@dataclass(frozen=True, slots=True)
class LabelRow:
    source: Path
    region: str
    label: str


def read_labels(export_dir: Path, labels_csv: Path) -> list[LabelRow]:
    with labels_csv.open(newline="", encoding="utf-8") as f:
        rows = [
            LabelRow(export_dir / r["source"], r["region"], r["label"]) for r in csv.DictReader(f)
        ]
    for row in rows:
        if row.label not in LABELS or row.region not in REGIONS:
            raise DatasetError(
                f"unknown label/region {row.label!r}/{row.region!r} for {row.source}"
            )
        if not row.source.is_file():
            raise DatasetError(f"missing image {row.source}")
    return rows


def write_row(row: LabelRow, export_dir: Path, out_dir: Path) -> None:
    rel = row.source.relative_to(export_dir)
    target = out_dir / row.label / f"{'_'.join(rel.with_suffix('').parts)}_{row.region}.jpg"
    if row.region == "full":
        shutil.copy2(row.source, target)
        return
    with Image.open(row.source) as im:
        half = im.width // 2
        box = (0, 0, half, im.height) if row.region == "left" else (half, 0, im.width, im.height)
        im.convert("RGB").crop(box).save(target, quality=95)


def curate(export_dir: Path, labels_csv: Path, out_dir: Path) -> dict[str, int]:
    rows = read_labels(export_dir, labels_csv)  # validate everything before writing anything
    for label in LABELS:
        # out_dir/<label> is generated output: rebuild it so removed rows do not linger
        shutil.rmtree(out_dir / label, ignore_errors=True)
        (out_dir / label).mkdir(parents=True)
    for row in rows:
        write_row(row, export_dir, out_dir)
    return {label: sum(row.label == label for row in rows) for label in LABELS}


if __name__ == "__main__":
    export, labels, out = (Path(arg) for arg in sys.argv[1:4])
    print(curate(export, labels, out))
