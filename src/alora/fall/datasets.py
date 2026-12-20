from __future__ import annotations

import csv
import glob
import os

import numpy as np

from .windows import GRAVITY, STRIDE, WINDOW, add_magnitude, make_windows, normalize

SISFALL_G_PER_LSB = (2 * 16) / (2 ** 13)  # ADXL345: +/-16g, 13-bit
_MOBIACT_FALLS = {"FOL", "FKL", "BSC", "SDL"}


def _windows_from_stream(acc: np.ndarray) -> np.ndarray:
    if acc.shape[0] < WINDOW:
        return np.empty((0, WINDOW, 4), dtype=np.float32)
    wins = make_windows(add_magnitude(acc.astype(np.float32)), WINDOW, STRIDE)
    return np.stack([normalize(w) for w in wins]) if len(wins) else np.empty((0, WINDOW, 4), dtype=np.float32)


def _to_ms2_if_g(acc: np.ndarray) -> np.ndarray:
    mag = np.sqrt((acc[:, :3] ** 2).sum(axis=1))
    med = float(np.median(mag)) if len(mag) else 0.0
    return acc * GRAVITY if 0.0 < med < 3.0 else acc


def _stack(xs: list, ys: list) -> tuple[np.ndarray, np.ndarray]:
    if not xs:
        return np.empty((0, WINDOW, 4), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.concatenate(xs).astype(np.float32), np.asarray(ys, dtype=np.int32)


def load_sisfall(root: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for fp in sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)):
        code = os.path.basename(fp)[0].upper()
        if code not in ("D", "F"):
            continue
        label = 1 if code == "F" else 0
        rows = []
        for line in open(fp, errors="ignore"):
            parts = [p for p in line.strip().rstrip(";").replace(";", ",").split(",") if p.strip()]
            if len(parts) < 3:
                continue
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
        if len(rows) < WINDOW:
            continue
        acc = np.asarray(rows, dtype=np.float32) * SISFALL_G_PER_LSB * GRAVITY
        w = _windows_from_stream(acc)
        if len(w):
            xs.append(w)
            ys += [label] * len(w)
    return _stack(xs, ys)


def load_mobiact(root: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for fp in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
        code = os.path.basename(fp).split("_")[0].upper()
        label = 1 if code in _MOBIACT_FALLS else 0
        with open(fp, errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if not header:
                continue
            cols = {h.strip().lower(): i for i, h in enumerate(header)}
            ax = next((cols[k] for k in ("acc_x", "ax", "accx", "x_acc") if k in cols), None)
            ay = next((cols[k] for k in ("acc_y", "ay", "accy", "y_acc") if k in cols), None)
            az = next((cols[k] for k in ("acc_z", "az", "accz", "z_acc") if k in cols), None)
            if ax is None or ay is None or az is None:
                continue
            rows = []
            for row in reader:
                try:
                    rows.append([float(row[ax]), float(row[ay]), float(row[az])])
                except (ValueError, IndexError):
                    continue
        if len(rows) < WINDOW:
            continue
        acc = _to_ms2_if_g(np.asarray(rows, dtype=np.float32))
        w = _windows_from_stream(acc)
        if len(w):
            xs.append(w)
            ys += [label] * len(w)
    return _stack(xs, ys)


def load_umafall(root: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for fp in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
        low = os.path.basename(fp).lower()
        if "_fall_" in low:
            label = 1
        elif "_adl_" in low:
            label = 0
        else:
            continue
        rows = []
        for line in open(fp, errors="ignore"):
            line = line.strip()
            if not line or line[0] in "%#":
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 7:
                parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            try:
                if int(float(parts[5])) != 0:  # SensorType 0 = accelerometer
                    continue
                rows.append([float(parts[2]), float(parts[3]), float(parts[4]), int(float(parts[6]))])
            except ValueError:
                continue
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float32)
        ids = arr[:, 3].astype(int)
        vals, counts = np.unique(ids, return_counts=True)
        keep = vals[int(np.argmax(counts))]
        acc = _to_ms2_if_g(arr[ids == keep][:, :3])
        w = _windows_from_stream(acc)
        if len(w):
            xs.append(w)
            ys += [label] * len(w)
    return _stack(xs, ys)


LOADERS = {"sisfall": load_sisfall, "mobiact": load_mobiact, "umafall": load_umafall}


def load_dataset(name: str, root: str, seed: int = 0, shuffle: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name}; choose from {sorted(LOADERS)}")
    x, y = LOADERS[name](root)
    if shuffle and len(x):
        perm = np.random.default_rng(seed).permutation(len(x))
        x, y = x[perm], y[perm]
    return x, y
