from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Lane(StrEnum):
    A = "A"
    B = "B"


class VehicleKind(StrEnum):
    SEDAN = "SEDAN"
    HATCHBACK = "HATCHBACK"
    TAXI = "TAXI"
    VAN = "VAN"
    AMBULANCE = "AMBULANCE"


class Light(StrEnum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


@dataclass(frozen=True, slots=True)
class PiMessage:
    model_version: str
    priority: Lane | None


@dataclass(frozen=True, slots=True)
class SplitImages:
    ambulance: list[Path]
    normal: list[Path]
