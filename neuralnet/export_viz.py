"""Export weights, samples, metrics and sweeps for the web page."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .data import load_mnist, one_hot, scale_pixels
from .network import NeuralNetwork

BOOK = {
    "title": "Make Your Own Neural Network",
    "author": "Tariq Rashid",
    "url": "https://www.amazon.com/dp/1530826608",
}


def _b64(array: np.ndarray) -> str:
    raw = np.ascontiguousarray(array, dtype="<f4").tobytes()
    return base64.b64encode(raw).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run", default="runs/mnist")
    parser.add_argument("--experiments", default="runs/experiments.json")
    parser.add_argument("--out", default="web/data.js")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    model = NeuralNetwork.load(Path(args.run) / "model.npz")
    metrics = json.loads((Path(args.run) / "metrics.json").read_text())

    raw = load_mnist(args.data_dir)
    x_train = scale_pixels(raw["x_train"]).reshape(len(raw["x_train"]), -1)
    y_train = raw["y_train"]
    x_test = scale_pixels(raw["x_test"]).reshape(len(raw["x_test"]), -1)
    y_test = raw["y_test"]

    test_loss, test_acc = model.evaluate(x_test, one_hot(y_test))

    # One correctly classified example per digit, preferring confident ones.
    probs = np.concatenate(
        [
            model.forward_batch(x_test[i : i + 1000])[1]
            for i in range(0, len(x_test), 1000)
        ]
    )
    confidence = probs.max(axis=1)
    samples = []
    for digit in range(10):
        candidates = np.flatnonzero((y_test == digit) & (probs.argmax(axis=1) == digit))
        # A confident sample would make the gradient bars nearly flat; pick
        # one around 80% so forward and backward views both have detail.
        scores = np.abs(confidence[candidates] - 0.8)
        idx = int(candidates[np.argmin(scores)])
        samples.append(
            {
                "label": digit,
                "pixels": raw["x_test"][idx].reshape(-1).astype(int).tolist(),
                "confidence": round(float(confidence[idx]), 4),
            }
        )

    rng = np.random.default_rng(args.seed)
    gallery_idx = rng.choice(len(x_train), size=12, replace=False)
    gallery = [
        {
            "label": int(y_train[i]),
            "pixels": raw["x_train"][i].reshape(-1).astype(int).tolist(),
        }
        for i in gallery_idx
    ]

    experiments = None
    exp_path = Path(args.experiments)
    if exp_path.exists():
        experiments = json.loads(exp_path.read_text())

    payload = {
        "meta": {
            "input": model.input_nodes,
            "hidden": model.hidden_nodes,
            "output": model.output_nodes,
            "params": model.n_params,
            "train_size": int(metrics["train_size"]),
            "test_size": int(metrics["test_size"]),
            "lr": metrics["config"]["lr"],
            "epochs": metrics["config"]["epochs"],
            "seed": metrics["config"]["seed"],
            "test_acc": round(float(test_acc), 4),
            "test_loss": round(float(test_loss), 4),
            "seconds": round(float(metrics["seconds"]), 1),
            "book": BOOK,
        },
        "weights": {
            "w1": _b64(model.w1),
            "b1": _b64(model.b1),
            "w2": _b64(model.w2),
            "b2": _b64(model.b2),
        },
        "history": metrics["history"],
        "samples": samples,
        "gallery": gallery,
        "experiments": experiments,
    }
    text = "window.NN_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)

    print(
        f"test accuracy {test_acc * 100:.2f}%  "
        f"{model.n_params:,} params  {out} ({out.stat().st_size / 1024:.0f} KB)"
    )


if __name__ == "__main__":
    main()
