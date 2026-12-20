from __future__ import annotations

from pathlib import Path

import numpy as np

from .windows import prep_window


def _interpreter(model_path: str):
    try:
        from tensorflow.lite.python.interpreter import Interpreter
    except Exception:
        try:
            from tflite_runtime.interpreter import Interpreter
        except Exception as e:
            raise RuntimeError("no TFLite runtime; install tensorflow or tflite-runtime") from e
    return Interpreter(model_path=model_path)


class FallDetector:
    def __init__(self, model_path: str, threshold: float = 0.5):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"fall model not found: {model_path}")
        self._itp = _interpreter(model_path)
        self._itp.allocate_tensors()
        self._in = self._itp.get_input_details()[0]
        self._out = self._itp.get_output_details()[0]
        self.threshold = threshold

    def _infer(self, window: np.ndarray) -> float:
        self._itp.set_tensor(self._in["index"], window.astype(np.float32)[None, ...])
        self._itp.invoke()
        return float(self._itp.get_tensor(self._out["index"]).ravel()[0])

    def probability(self, raw_xyz) -> float:
        return self._infer(prep_window(raw_xyz))

    def is_fall(self, raw_xyz) -> bool:
        return self.probability(raw_xyz) >= self.threshold
