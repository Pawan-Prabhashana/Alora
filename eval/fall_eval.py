from __future__ import annotations

import argparse
import collections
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


def event_metrics(prob: np.ndarray, trials: np.ndarray, y: np.ndarray, thr: float = 0.5, k: int = 1) -> dict:
    """Per-trial detection. A fall is declared when >= k consecutive windows exceed thr
    (k=1 is the naive 'any window' rule, which over-alarms; k>1 debounces it)."""
    seq: dict = collections.OrderedDict()
    label: dict = {}
    for p, tr, yt in zip(prob, trials, y):
        seq.setdefault(tr, []).append(float(p))
        label[tr] = int(yt)
    ev_true, ev_pred = [], []
    for tr, ps in seq.items():
        run = fired = 0
        for p in ps:
            run = run + 1 if p >= thr else 0
            if run >= k:
                fired = 1
                break
        ev_true.append(label[tr])
        ev_pred.append(fired)
    return metrics(np.array(ev_true), np.array(ev_pred, dtype=float), 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sisfall", "mobiact", "umafall"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--event-k", type=int, default=7, help="consecutive positive windows to declare a fall")
    ap.add_argument("--out", default="eval/fall_results.json")
    args = ap.parse_args()

    from tensorflow.keras.callbacks import EarlyStopping

    X, y, subs, trials = load_dataset_grouped(args.dataset, args.data_root)
    if len(X) == 0:
        raise SystemExit(f"no windows loaded for {args.dataset} under {args.data_root!r}")

    _, _, test_subs = subject_split(X, y, subs, test_frac=args.test_frac, seed=args.seed)
    te = np.isin(subs, list(test_subs))
    Xtr, ytr = X[~te], y[~te]
    Xte, yte, trials_te = X[te], y[te], trials[te]
    print(f"windows: {len(X)} | train {len(Xtr)} test {len(Xte)} | held-out subjects: {sorted(test_subs)}")
    print(f"train fall%={100 * ytr.mean():.1f}  test fall%={100 * yte.mean():.1f}")
    if ytr.min() == ytr.max() or yte.min() == yte.max():
        raise SystemExit("degenerate split; try a different --seed or --test-frac")

    perm = np.random.default_rng(args.seed).permutation(len(Xtr))
    Xtr, ytr = Xtr[perm], ytr[perm]
    n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
    class_weight = {0: 1.0, 1: round(n0 / n1, 3) if n1 else 1.0}  # up-weight the fall class

    model = build_model()
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(Xtr, ytr, epochs=args.epochs, batch_size=32, verbose=2,
              validation_split=0.15, class_weight=class_weight, callbacks=[es])

    prob = model.predict(Xte, verbose=0).ravel()
    summary = {
        "dataset": args.dataset,
        "split": "subject-independent",
        "n_windows": int(len(X)),
        "n_train": int(len(Xtr)),
        "n_test_windows": int(len(Xte)),
        "n_test_events": int(len(set(trials_te.tolist()))),
        "held_out_subjects": sorted(test_subs),
        "class_weight": class_weight,
        "window_metrics": metrics(yte, prob),
        "event_any_window": event_metrics(prob, trials_te, yte, k=1),
        "event_debounced": {"k": args.event_k, **event_metrics(prob, trials_te, yte, k=args.event_k)},
        "event_k_sweep": {str(kk): event_metrics(prob, trials_te, yte, k=kk) for kk in (1, 2, 3, 5, 7, 10, 15)},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n== SUBJECT-INDEPENDENT FALL EVAL ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
