from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from alora.fall.datasets import load_mobiact, load_sisfall, load_umafall
from alora.fall.windows import CHANNELS, WINDOW

N = 220
rng = np.random.default_rng(0)


def _write(path: str, text: str) -> None:
    with open(path, "w") as f:
        f.write(text)


def test_sisfall_loader():
    with tempfile.TemporaryDirectory() as d:
        for prefix, fn in (("D01", "D01_SA01_R01.txt"), ("F01", "F01_SA01_R01.txt")):
            lines = []
            for _ in range(N):
                ax, ay, az = rng.integers(-20, 20), rng.integers(-20, 20), 256 + rng.integers(-15, 15)
                lines.append(f"{ax},{ay},{az}, 0,0,0, 0,0,0;")
            _write(os.path.join(d, fn), "\n".join(lines))
        X, y = load_sisfall(d)
        assert X.shape[1:] == (WINDOW, CHANNELS) and len(X) > 0
        assert set(y.tolist()) == {0, 1}


def test_mobiact_loader():
    with tempfile.TemporaryDirectory() as d:
        for fn in ("STD_1_1_annotated.csv", "FOL_2_1_annotated.csv"):
            rows = ["timestamp,rel_time,acc_x,acc_y,acc_z,gyro_x,label"]
            for i in range(N):
                rows.append(f"{i},{i*0.01:.2f},{rng.normal(0,0.3):.3f},{rng.normal(0,0.3):.3f},"
                            f"{9.8+rng.normal(0,0.3):.3f},0.0,X")
            _write(os.path.join(d, fn), "\n".join(rows))
        X, y = load_mobiact(d)
        assert X.shape[1:] == (WINDOW, CHANNELS) and len(X) > 0
        assert set(y.tolist()) == {0, 1}


def test_umafall_loader():
    with tempfile.TemporaryDirectory() as d:
        for fn in ("UMAFall_Subject_01_ADL_Walking_1.csv", "UMAFall_Subject_01_Fall_backward_1.csv"):
            rows = ["% UMA Fall sample file", "TimeStamp;SampleNo;X-Axis;Y-Axis;Z-Axis;Sensor Type;Sensor ID"]
            for i in range(N):
                rows.append(f"{i};{i};{rng.normal(0,0.05):.4f};{rng.normal(0,0.05):.4f};"
                            f"{1.0+rng.normal(0,0.05):.4f};0;0")  # g units -> auto-scaled
            _write(os.path.join(d, fn), "\n".join(rows))
        X, y = load_umafall(d)
        assert X.shape[1:] == (WINDOW, CHANNELS) and len(X) > 0
        assert set(y.tolist()) == {0, 1}
        # g-unit input should have been scaled to ~9.8 m/s^2 before normalization (sanity: finite)
        assert np.isfinite(X).all()


if __name__ == "__main__":
    test_sisfall_loader()
    test_mobiact_loader()
    test_umafall_loader()
    print("fall dataset loader tests passed")
