"""Small sweeps over learning rate and hidden nodes.

The book's last chapters look at how these two choices change accuracy.
To keep the sweep quick, each run uses a 20,000-image slice of the
training set and two epochs; the numbers are for comparison, not for
the final model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_mnist, one_hot, scale_pixels
from .train import train_network

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="runs/experiments.json")
    parser.add_argument("--train-limit", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    raw = load_mnist(args.data_dir)
    x_train = scale_pixels(raw["x_train"]).reshape(len(raw["x_train"]), -1)
    y_train = one_hot(raw["y_train"])
    x_test = scale_pixels(raw["x_test"]).reshape(len(raw["x_test"]), -1)
    y_test = one_hot(raw["y_test"])

    rng = np.random.default_rng(args.seed)
    subset = rng.permutation(len(x_train))[: args.train_limit]
    x_sub, y_sub = x_train[subset], y_train[subset]

    def run(label: str, **kwargs) -> dict:
        started = time.time()
        _, metrics = train_network(
            x_sub,
            y_sub,
            x_test,
            y_test,
            epochs=args.epochs,
            seed=args.seed,
            verbose=False,
            **kwargs,
        )
        result = {
            "label": label,
            "test_acc": metrics["final"]["test_acc"],
            "seconds": time.time() - started,
            **kwargs,
        }
        print(
            f"{label:>18}  test {result['test_acc'] * 100:5.1f}%  "
            f"{result['seconds']:.1f}s",
            flush=True,
        )
        return result

    learning_rates = [0.03, 0.05, 0.1, 0.2, 0.4]
    hidden_nodes = [10, 30, 100, 300]
    payload = {
        "train_size": args.train_limit,
        "epochs": args.epochs,
        "learning_rate": [
            run(f"lr={lr}", lr=lr, hidden=100) for lr in learning_rates
        ],
        "hidden_nodes": [
            run(f"hidden={n}", lr=0.2, hidden=n) for n in hidden_nodes
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
