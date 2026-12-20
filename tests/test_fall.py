from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np


def test_train_export_infer_smoke():
    from alora.fall.detector import FallDetector
    from alora.fall.train import train_and_export

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fall.tflite")
        _, (Xv, yv) = train_and_export(path, epochs=6, seed=3)
        assert os.path.exists(path) and os.path.getsize(path) > 0

        det = FallDetector(path, threshold=0.5)
        probs = np.array([det._infer(w) for w in Xv])
        assert probs[yv == 1].mean() > probs[yv == 0].mean()
        acc = ((probs >= 0.5).astype(int) == yv).mean()
        assert acc > 0.75, acc


if __name__ == "__main__":
    test_train_export_infer_smoke()
    print("fall smoke test passed")
