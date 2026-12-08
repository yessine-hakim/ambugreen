from ambugreen.schema import SplitImages
from ambugreen.settings import get_settings, project_root
from ambugreen.split import load_test_split


def load() -> SplitImages:
    settings = get_settings()
    return load_test_split(
        project_root() / settings.data.dataset_dir,
        settings.model.seed,
        settings.data.split_folds,
        settings.data.test_folds,
    )


def group(path) -> str:
    return path.stem.rsplit("_", 1)[0]


def test_test_split_matches_notebook_counts() -> None:
    split = load()
    assert (len(split.ambulance), len(split.normal)) == (39, 99)


def test_test_split_is_deterministic() -> None:
    assert load() == load()


def test_test_split_keeps_photo_halves_together() -> None:
    split = load()
    chosen = set(split.ambulance) | set(split.normal)
    data = project_root() / get_settings().data.dataset_dir
    groups = {group(p) for p in chosen}
    everything = list(data.glob("*/*.jpg"))
    assert all(p in chosen for p in everything if group(p) in groups)
