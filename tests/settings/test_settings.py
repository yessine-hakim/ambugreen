from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ambugreen.settings import get_settings, load_settings, project_root, reset_settings


def test_loads_yaml_values() -> None:
    reset_settings()
    settings = get_settings()
    assert settings.decision.confirm_frames == 3
    assert settings.uno.yellow_s == 3.0
    assert settings.model.num_threads == 4


def test_rejects_nan(tmp_path: Path) -> None:
    raw = yaml.safe_load((project_root() / "config" / "ambugreen.yaml").read_text())
    raw["decision"]["trigger_threshold"] = float("nan")
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_settings(bad)
