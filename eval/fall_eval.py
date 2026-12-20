from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from alora.fall.datasets import load_dataset_grouped, subject_split
from alora.fall.model import build_model


def metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> dict:
    pred = (y_prob >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    n = len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "accuracy": round((tp + tn) / n, 3) if n else 0.0,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(2 * prec * rec / (prec + rec), 3) if (prec + rec) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sisfall", "mobiact", "umafall"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval/fall_results.json")
    args = ap.parse_args()

    X, y, g = load_dataset_grouped(args.dataset, args.data_root)
    if len(X) == 0:
        raise SystemExit(f"no windows loaded for {args.dataset} under {args.data_root!r}")
    (Xtr, ytr), (Xte, yte), test_subs = subject_split(X, y, g, test_frac=args.test_frac, seed=args.seed)
    print(f"windows: {len(X)} | train {len(Xtr)} test {len(Xte)} | held-out subjects: {test_subs}")
    print(f"train fall%={100 * ytr.mean():.1f}  test fall%={100 * yte.mean():.1f}")
    if ytr.min() == ytr.max() or yte.min() == yte.max():
        raise SystemExit("degenerate split (a side has one class); try a different --seed or --test-frac")

    model = build_model()
    model.fit(Xtr, ytr, epochs=args.epochs, batch_size=32, verbose=2, validation_data=(Xte, yte))
    prob = model.predict(Xte, verbose=0).ravel()

    summary = {
        "dataset": args.dataset,
        "split": "subject-independent",
        "n_windows": int(len(X)),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "held_out_subjects": test_subs,
        "metrics": metrics(yte, prob),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n== SUBJECT-INDEPENDENT FALL EVAL ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
