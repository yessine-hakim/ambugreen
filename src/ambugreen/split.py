"""Rebuild the notebook's test split so the simulation only shows photos the model never trained on."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from ambugreen.exceptions import DatasetError
from ambugreen.schema import SplitImages

CLASSES = ("ambulance", "normal")  # same order as the notebook: label 0 = ambulance


def photo_group(path: Path) -> str:
    # both lane halves of one 2-lane photo share a group, so they never land in different splits
    return path.stem.rsplit("_", 1)[0]


def class_images(dataset_dir: Path, name: str) -> list[Path]:
    files = sorted((dataset_dir / name).glob("*.jpg"))
    if not files:
        raise DatasetError(f"no images in {dataset_dir / name}")
    return files


def load_test_split(dataset_dir: Path, seed: int, n_splits: int, test_folds: int) -> SplitImages:
    """Same algorithm and order as notebook section 3, so the folds come out identical."""
    per_class = [class_images(dataset_dir, name) for name in CLASSES]
    paths = [p for files in per_class for p in files]
    labels = np.concatenate([np.full(len(files), i) for i, files in enumerate(per_class)])
    groups = np.array([photo_group(p) for p in paths])
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_of = np.empty(len(paths), dtype=int)
    for fold, (_, idx) in enumerate(folds.split(paths, labels, groups)):
        fold_of[idx] = fold
    test = fold_of < test_folds
    return SplitImages(
        ambulance=[p for p, t, y in zip(paths, test, labels) if t and y == 0],
        normal=[p for p, t, y in zip(paths, test, labels) if t and y == 1],
    )
