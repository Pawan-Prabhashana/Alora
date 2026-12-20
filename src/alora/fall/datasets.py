from __future__ import annotations

import csv
import glob
import os
import re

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


def _subject(dataset: str, name: str) -> str:
    parts = name.split("_")
    if dataset == "sisfall":
        return parts[1] if len(parts) > 1 else name          # D01_SA01_R01.txt -> SA01
    if dataset == "mobiact":
        return parts[1] if len(parts) > 1 else name          # ACT_<subj>_<trial>_...csv -> <subj>
    if dataset == "umafall":
        m = re.search(r"[Ss]ubject[_-]?(\d+)", name)          # ..._Subject_01_... -> 01
        return m.group(1) if m else name
    return name


def _collect(dataset: str, rows_label_subject_trial):
    xs, ys, gs, ts = [], [], [], []
    for acc, label, subj, trial in rows_label_subject_trial:
        w = _windows_from_stream(acc)
        if len(w):
            xs.append(w)
            ys += [label] * len(w)
            gs += [subj] * len(w)
            ts += [trial] * len(w)
    if not xs:
        empty = np.empty((0,), dtype=object)
        return np.empty((0, WINDOW, 4), dtype=np.float32), np.empty((0,), dtype=np.int32), empty, empty
    return (np.concatenate(xs).astype(np.float32), np.asarray(ys, dtype=np.int32),
            np.asarray(gs, dtype=object), np.asarray(ts, dtype=object))


def load_sisfall(root: str):
    def gen():
        for fp in sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)):
            name = os.path.basename(fp)
            if name[0].upper() not in ("D", "F"):
                continue
            label = 1 if name[0].upper() == "F" else 0
            rows = []
            for line in open(fp, errors="ignore"):
                parts = [p for p in line.strip().rstrip(";").replace(";", ",").split(",") if p.strip()]
                if len(parts) < 3:
                    continue
                try:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue
            if len(rows) >= WINDOW:
                yield (np.asarray(rows, dtype=np.float32) * SISFALL_G_PER_LSB * GRAVITY, label,
                       _subject("sisfall", name), os.path.splitext(name)[0])
    return _collect("sisfall", gen())


def load_mobiact(root: str):
    def gen():
        for fp in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
            name = os.path.basename(fp)
            label = 1 if name.split("_")[0].upper() in _MOBIACT_FALLS else 0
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
            if len(rows) >= WINDOW:
                yield (_to_ms2_if_g(np.asarray(rows, dtype=np.float32)), label,
                       _subject("mobiact", name), os.path.splitext(name)[0])
    return _collect("mobiact", gen())


def load_umafall(root: str):
    def gen():
        for fp in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
            name = os.path.basename(fp)
            low = name.lower()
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
                    if int(float(parts[5])) != 0:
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
            yield (_to_ms2_if_g(arr[ids == keep][:, :3]), label,
                   _subject("umafall", name), os.path.splitext(name)[0])
    return _collect("umafall", gen())


LOADERS = {"sisfall": load_sisfall, "mobiact": load_mobiact, "umafall": load_umafall}


def load_dataset_grouped(name: str, root: str):
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name}; choose from {sorted(LOADERS)}")
    return LOADERS[name](root)


def load_dataset(name: str, root: str, seed: int = 0, shuffle: bool = True):
    x, y, _, _ = load_dataset_grouped(name, root)
    if shuffle and len(x):
        perm = np.random.default_rng(seed).permutation(len(x))
        x, y = x[perm], y[perm]
    return x, y


def subject_split(x, y, groups, test_frac: float = 0.3, seed: int = 0):
    subs = sorted(set(groups.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    n_test = max(1, int(round(len(subs) * test_frac)))
    test = set(subs[:n_test])
    mask = np.array([g in test for g in groups])
    return (x[~mask], y[~mask]), (x[mask], y[mask]), sorted(test)
