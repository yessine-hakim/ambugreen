from functools import cache
from pathlib import Path
from threading import Lock

import yaml
from pydantic import BaseModel, FiniteFloat, PositiveInt
from pydantic_settings import BaseSettings


@cache
def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("pyproject.toml not found above the ambugreen package")


class ModelSettings(BaseModel):
    input_size: int
    alpha: FiniteFloat
    epochs_head: int
    epochs_finetune: int
    batch_size: int
    seed: int
    tflite_path: Path
    num_threads: PositiveInt  # interpreter threads: 4 uses every Pi 4 core


class DataSettings(BaseModel):
    dataset_dir: Path
    labels_csv: Path
    split_folds: int  # the notebook's StratifiedGroupKFold folds
    test_folds: int  # folds below this index form the test split


class DecisionSettings(BaseModel):
    trigger_threshold: FiniteFloat
    release_threshold: FiniteFloat
    release_after_s: FiniteFloat
    cooldown_s: FiniteFloat
    confirm_frames: int
    max_request_s: FiniteFloat  # longest a lane holds priority before the Pi gives up on it


class UnoSettings(BaseModel):
    normal_green_s: FiniteFloat
    yellow_s: FiniteFloat
    all_red_s: FiniteFloat
    max_priority_s: FiniteFloat
    heartbeat_timeout_s: FiniteFloat


class PiSettings(BaseModel):
    heartbeat_period_s: FiniteFloat
    fps: int
    camera_a: int | str  # webcam number or /dev path, or a phone's stream address
    camera_b: int | str
    serial_port: str
    serial_baud: PositiveInt  # must match Serial.begin in the sketch
    frame_max_age_s: FiniteFloat  # a lane whose picture is older counts as lost
    reconnect_s: FiniteFloat  # wait between attempts to reopen a camera or the serial port


class SimulationSettings(BaseModel):
    tick_hz: int
    car_speed_px_s: FiniteFloat
    ambulance_speed_px_s: FiniteFloat
    car_every_s: FiniteFloat
    camera_zone_px: FiniteFloat
    speed_steps: list[FiniteFloat]  # +/- keys step through these speed factors
    demo_duration_s: FiniteFloat
    demo_ambulance_every_s: FiniteFloat
    demo_seed: int


class Settings(BaseSettings):
    model: ModelSettings
    data: DataSettings
    decision: DecisionSettings
    uno: UnoSettings
    pi: PiSettings
    simulation: SimulationSettings


def load_settings(path: Path) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


_settings: Settings | None = None
_lock = Lock()


def get_settings() -> Settings:
    global _settings
    with _lock:
        if _settings is None:
            _settings = load_settings(project_root() / "config" / "ambugreen.yaml")
        return _settings


def reset_settings() -> None:
    global _settings
    with _lock:
        _settings = None
