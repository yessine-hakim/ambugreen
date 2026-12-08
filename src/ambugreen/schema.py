from dataclasses import dataclass
from enum import StrEnum


class Lane(StrEnum):
    A = "A"
    B = "B"


class Light(StrEnum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


@dataclass(frozen=True, slots=True)
class PiMessage:
    model_version: str
    priority: Lane | None
