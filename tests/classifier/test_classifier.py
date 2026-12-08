from pathlib import Path

import numpy as np
from PIL import Image

from ambugreen.classifier import TfliteClassifier


def test_scores_in_unit_range(tiny_int8_model: Path) -> None:
    classifier = TfliteClassifier(tiny_int8_model)
    pixels = np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    score = classifier.score(Image.fromarray(pixels))
    assert 0.0 <= score <= 1.0
    assert len(classifier.version) == 8
