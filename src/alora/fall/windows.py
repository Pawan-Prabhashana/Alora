from __future__ import annotations

import numpy as np

SAMPLE_RATE = 50
WINDOW = 128
STRIDE = 64
GRAVITY = 9.81
CHANNELS = 4


def add_magnitude(acc: np.ndarray) -> np.ndarray:
    mag = np.sqrt((acc[..., :3] ** 2).sum(axis=-1, keepdims=True))
    return np.concatenate([acc[..., :3], mag], axis=-1)


def normalize(window: np.ndarray) -> np.ndarray:
    mean = window.mean(axis=0, keepdims=True)
    std = window.std(axis=0, keepdims=True) + 1e-6
    return ((window - mean) / std).astype(np.float32)


def make_windows(stream: np.ndarray, window: int = WINDOW, stride: int = STRIDE) -> np.ndarray:
    if stream.shape[0] < window:
        pad = np.repeat(stream[-1:], window - stream.shape[0], axis=0)
        stream = np.concatenate([stream, pad], axis=0)
    idx = range(0, stream.shape[0] - window + 1, stride)
    return np.stack([stream[i:i + window] for i in idx])


def prep_window(raw_xyz, window: int = WINDOW) -> np.ndarray:
    acc = np.asarray(raw_xyz, dtype=np.float32)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("expected a (T, 3) accelerometer stream in m/s^2")
    if acc.shape[0] >= window:
        acc = acc[-window:]
    else:
        pad = np.repeat(acc[-1:], window - acc.shape[0], axis=0)
        acc = np.concatenate([acc, pad], axis=0)
    return normalize(add_magnitude(acc))


def _walking(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SAMPLE_RATE
    freq = rng.uniform(1.4, 2.2)
    amp = rng.uniform(0.6, 2.5, size=3)
    base = np.zeros((n, 3), dtype=np.float32)
    base[:, 2] = GRAVITY
    osc = amp * np.sin(2 * np.pi * freq * t[:, None] + rng.uniform(0, 2 * np.pi, size=3))
    noise = rng.normal(0, 0.3, size=(n, 3))
    return (base + osc + noise).astype(np.float32)


def _adl_window(rng: np.random.Generator) -> np.ndarray:
    return _walking(WINDOW, rng)


def _fall_window(rng: np.random.Generator) -> np.ndarray:
    w = _walking(WINDOW, rng) * 0.6
    start = int(rng.integers(WINDOW // 4, WINDOW // 2))
    freefall = int(rng.integers(6, 14))
    w[start:start + freefall, :] = rng.normal(0, 1.0, size=(freefall, 3))
    impact = start + freefall
    spike = int(rng.integers(3, 7))
    peak = rng.uniform(25, 45)
    w[impact:impact + spike, :] += rng.normal(0, 4, size=(spike, 3))
    w[impact:impact + spike, 2] += peak
    rest = impact + spike
    if rest < WINDOW:
        w[rest:, :] = np.array([0.0, 0.0, GRAVITY]) + rng.normal(0, 0.25, size=(WINDOW - rest, 3))
    return w.astype(np.float32)


def synth_dataset(n_adl: int = 400, n_fall: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    adl = np.stack([normalize(add_magnitude(_adl_window(rng))) for _ in range(n_adl)])
    fall = np.stack([normalize(add_magnitude(_fall_window(rng))) for _ in range(n_fall)])
    X = np.concatenate([adl, fall]).astype(np.float32)
    y = np.concatenate([np.zeros(n_adl), np.ones(n_fall)]).astype(np.int32)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]
