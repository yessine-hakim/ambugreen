"""Int8 TFLite ambulance scorer, the same code path the Pi will run."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

AMBULANCE_INDEX = 0  # class order: 0 = ambulance, 1 = normal


class TfliteClassifier:
    """Scores one camera frame. The model takes raw RGB pixels in [0, 255]: scaling is in the graph."""

    def __init__(self, model_path: Path, num_threads: int = 1) -> None:
        self.interpreter = interpreter_class()(model_path=str(model_path), num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:8]

    def score(self, image: Image.Image) -> float:
        _, height, width, _ = self.input["shape"]
        pixels = np.asarray(image.convert("RGB").resize((width, height)), dtype=np.float32)
        self.interpreter.set_tensor(self.input["index"], quantize(pixels, self.input)[None])
        self.interpreter.invoke()
        probs = dequantize(self.interpreter.get_tensor(self.output["index"])[0], self.output)
        return float(np.clip(probs[AMBULANCE_INDEX], 0.0, 1.0))


def interpreter_class() -> type:
    """LiteRT on the Pi (light, maintained); tf.lite on Windows, where LiteRT has no wheels."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        # Imported here so the Pi never needs full TensorFlow installed.
        import tensorflow as tf

        return tf.lite.Interpreter
    return Interpreter


def quantize(values: np.ndarray, detail: dict) -> np.ndarray:
    scale, zero_point = detail["quantization"]
    if scale == 0:  # float tensor
        return values.astype(detail["dtype"])
    info = np.iinfo(detail["dtype"])
    return np.clip(np.round(values / scale + zero_point), info.min, info.max).astype(
        detail["dtype"]
    )


def dequantize(values: np.ndarray, detail: dict) -> np.ndarray:
    scale, zero_point = detail["quantization"]
    if scale == 0:
        return values.astype(np.float32)
    return (values.astype(np.float32) - zero_point) * scale
