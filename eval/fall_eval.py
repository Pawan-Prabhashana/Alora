from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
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


def run_once(X, y, subs, trials, seed, epochs, event_k):
    from tensorflow.keras.callbacks import EarlyStopping

    _, _, test_subs = subject_split(X, y, subs, test_frac=0.3, seed=seed)
    te = np.isin(subs, list(test_subs))
    Xtr, ytr = X[~te], y[~te]
    Xte, yte, trials_te = X[te], y[te], trials[te]
    if ytr.min() == ytr.max() or yte.min() == yte.max():
        raise SystemExit(f"degenerate split at seed {seed}; try other seeds")

    perm = np.random.default_rng(seed).permutation(len(Xtr))
    Xtr, ytr = Xtr[perm], ytr[perm]
    n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
    cw = {0: 1.0, 1: round(n0 / n1, 3) if n1 else 1.0}

    model = build_model()
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(Xtr, ytr, epochs=epochs, batch_size=32, verbose=0,
              validation_split=0.15, class_weight=cw, callbacks=[es])
    prob = model.predict(Xte, verbose=0).ravel()
    return {
        "seed": seed,
        "held_out_subjects": sorted(test_subs),
        "window": metrics(yte, prob),
        "event": {"k": event_k, **event_metrics(prob, trials_te, yte, k=event_k)},
        "event_k_sweep": {str(kk): event_metrics(prob, trials_te, yte, k=kk) for kk in (1, 2, 3, 5, 7, 10, 15)},
    }


def _agg(runs, block):
    out = {}
    for key in ("accuracy", "precision", "recall", "f1"):
        vals = [r[block][key] for r in runs]
        out[key] = {"mean": round(statistics.mean(vals), 3),
                    "std": round(statistics.pstdev(vals), 3) if len(vals) > 1 else 0.0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sisfall", "mobiact", "umafall"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=1, help="number of subject-split seeds to average over")
    ap.add_argument("--event-k", type=int, default=7)
    ap.add_argument("--out", default="eval/fall_results.json")
    args = ap.parse_args()

    X, y, subs, trials = load_dataset_grouped(args.dataset, args.data_root)
    if len(X) == 0:
        raise SystemExit(f"no windows loaded for {args.dataset} under {args.data_root!r}")
    print(f"{args.dataset}: {len(X)} windows, {len(set(subs.tolist()))} subjects, fall%={100 * y.mean():.1f}")

    runs = []
    for s in range(args.seeds):
        r = run_once(X, y, subs, trials, seed=s, epochs=args.epochs, event_k=args.event_k)
        runs.append(r)
        w, e = r["window"], r["event"]
        print(f"seed {s}: window P/R/F1 {w['precision']}/{w['recall']}/{w['f1']}  "
              f"event(k={args.event_k}) P/R/F1 {e['precision']}/{e['recall']}/{e['f1']}")

    summary = {
        "dataset": args.dataset,
        "split": "subject-independent",
        "seeds": args.seeds,
        "event_k": args.event_k,
        "n_windows": int(len(X)),
        "window_mean_std": _agg(runs, "window"),
        "event_mean_std": _agg(runs, "event"),
        "runs": runs,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n== SUBJECT-INDEPENDENT FALL EVAL (mean over seeds) ==")
    print("window:", json.dumps(summary["window_mean_std"]))
    print(f"event (k={args.event_k}):", json.dumps(summary["event_mean_std"]))


if __name__ == "__main__":
    main()
