from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from alora.fall.windows import CHANNELS, WINDOW, make_windows, prep_window, synth_dataset


def test_dataset_shapes_and_balance():
    X, y = synth_dataset(n_adl=50, n_fall=50, seed=1)
    assert X.shape == (100, WINDOW, CHANNELS)
    assert set(np.unique(y).tolist()) == {0, 1}
    assert int(y.sum()) == 50


def test_fall_windows_have_sharper_peaks():
    X, y = synth_dataset(n_adl=100, n_fall=100, seed=2)
    mag = X[..., 3]
    fall_peak = np.abs(mag[y == 1]).max(axis=1).mean()
    adl_peak = np.abs(mag[y == 0]).max(axis=1).mean()
    assert fall_peak > adl_peak * 1.3, (fall_peak, adl_peak)


def test_prep_window_pads_and_trims():
    rng = np.random.default_rng(0)
    assert prep_window(rng.normal(0, 1, size=(40, 3))).shape == (WINDOW, CHANNELS)
    assert prep_window(rng.normal(0, 1, size=(500, 3))).shape == (WINDOW, CHANNELS)


def test_prep_window_rejects_bad_shape():
    try:
        prep_window(np.zeros((10, 2)))
        assert False, "should reject non-(T,3) input"
    except ValueError:
        pass


def test_make_windows_slides():
    stream = np.random.default_rng(0).normal(0, 1, size=(300, 4))
    w = make_windows(stream, window=WINDOW, stride=64)
    assert w.shape[1:] == (WINDOW, 4) and w.shape[0] >= 2


if __name__ == "__main__":
    test_dataset_shapes_and_balance()
    test_fall_windows_have_sharper_peaks()
    test_prep_window_pads_and_trims()
    test_prep_window_rejects_bad_shape()
    test_make_windows_slides()
    print("fall windows tests passed")
