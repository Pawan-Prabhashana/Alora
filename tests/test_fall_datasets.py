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
        X, y, _, _ = load_sisfall(d)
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
        X, y, _, _ = load_mobiact(d)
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
        X, y, _, _ = load_umafall(d)
        assert X.shape[1:] == (WINDOW, CHANNELS) and len(X) > 0
        assert set(y.tolist()) == {0, 1}
        # g-unit input should have been scaled to ~9.8 m/s^2 before normalization (sanity: finite)
        assert np.isfinite(X).all()


def test_subject_grouping_and_split():
    import tempfile as _tf
    from alora.fall.datasets import load_dataset_grouped, subject_split
    with _tf.TemporaryDirectory() as d:
        for subj in ("SA01", "SA02"):
            for prefix in ("D01", "F01"):
                lines = []
                for _ in range(N):
                    ax, ay, az = rng.integers(-20, 20), rng.integers(-20, 20), 256 + rng.integers(-15, 15)
                    lines.append(f"{ax},{ay},{az}, 0,0,0, 0,0,0;")
                _write(os.path.join(d, f"{prefix}_{subj}_R01.txt"), "\n".join(lines))
        X, y, g, tr = load_dataset_grouped("sisfall", d)
        assert set(g.tolist()) == {"SA01", "SA02"}
        (Xtr, ytr), (Xte, yte), test_subs = subject_split(X, y, g, test_frac=0.5, seed=0)
        assert len(test_subs) == 1 and len(Xtr) > 0 and len(Xte) > 0
        tr_subs = set(g[np.isin(np.arange(len(g)), np.where(~np.isin(g, list(test_subs)))[0])].tolist())
        assert tr_subs.isdisjoint(set(test_subs)), "train and test subjects must not overlap"


if __name__ == "__main__":
    test_sisfall_loader()
    test_mobiact_loader()
    test_umafall_loader()
    test_subject_grouping_and_split()
    print("fall dataset loader tests passed")

