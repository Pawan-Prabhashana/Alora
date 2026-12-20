from __future__ import annotations

import argparse
from pathlib import Path

from .model import build_model
from .windows import synth_dataset


def export_tflite(model, out_path: Path, quantize: bool = False) -> None:
    import tensorflow as tf

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(conv.convert())


def train_and_export(out_path: str = "models/fall.tflite", epochs: int = 8, seed: int = 0,
                     quantize: bool = False, dataset: str = "synthetic", data_root: str | None = None):
    if dataset == "synthetic":
        X, y = synth_dataset(seed=seed)
    else:
        from .datasets import load_dataset
        X, y = load_dataset(dataset, data_root or ".", seed=seed)
        if len(X) == 0:
            raise SystemExit(f"no windows loaded for {dataset} under {data_root!r}")
    cut = int(len(X) * 0.8)
    model = build_model()
    model.fit(X[:cut], y[:cut], validation_data=(X[cut:], y[cut:]),
              epochs=epochs, batch_size=32, verbose=2)
    export_tflite(model, Path(out_path), quantize=quantize)
    return model, (X[cut:], y[cut:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/fall.tflite")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--dataset", default="synthetic",
                    choices=["synthetic", "sisfall", "mobiact", "umafall"])
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    train_and_export(args.out, args.epochs, quantize=args.quantize,
                     dataset=args.dataset, data_root=args.data_root)


if __name__ == "__main__":
    main()
