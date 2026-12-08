import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ambugreen.classifier import TfliteClassifier, interpreter_class


def test_scores_in_unit_range(tiny_int8_model: Path) -> None:
    classifier = TfliteClassifier(tiny_int8_model)
    pixels = np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    score = classifier.score(Image.fromarray(pixels))
    assert 0.0 <= score <= 1.0
    assert len(classifier.version) == 8


class FakeLiteRtInterpreter:
    """Stands in for ai_edge_litert's Interpreter, which has no Windows wheels."""


def test_prefers_litert_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType("ai_edge_litert.interpreter")
    fake.Interpreter = FakeLiteRtInterpreter
    monkeypatch.setitem(sys.modules, "ai_edge_litert", types.ModuleType("ai_edge_litert"))
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", fake)
    assert interpreter_class() is FakeLiteRtInterpreter


def test_falls_back_to_tf_lite_without_litert(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ai_edge_litert", None)  # None makes the import fail
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", None)
    assert interpreter_class().__module__.startswith("tensorflow")
