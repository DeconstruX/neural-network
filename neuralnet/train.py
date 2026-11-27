"""Train the network on MNIST."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_mnist, one_hot, scale_pixels
from .network import NeuralNetwork

__all__ = ["train_network", "main"]


def train_network(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    hidden: int = 100,
    lr: float = 0.1,
    epochs: int = 5,
    batch_size: int = 1,
    seed: int = 1,
    limit: int | None = None,
    verbose: bool = True,
) -> tuple[NeuralNetwork, dict]:
    """Train a fresh network and return it with per-epoch metrics."""
    if limit is not None:
        x_train = x_train[:limit]
        y_train = y_train[:limit]

    model = NeuralNetwork(
        x_train.shape[1], hidden, 10, learning_rate=lr, seed=seed
    )
    rng = np.random.default_rng(seed)
    started = time.time()
    history = []

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        order = rng.permutation(len(x_train))
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            if batch_size == 1:
                loss = model.train(x_train[idx[0]], y_train[idx[0]])
            else:
                loss = model.train_batch(x_train[idx], y_train[idx])
            loss_sum += loss * len(idx)
        train_loss = loss_sum / len(order)
        train_loss_eval, train_acc = model.evaluate(x_train, y_train)
        test_loss, test_acc = model.evaluate(x_test, y_test)
        seconds = time.time() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_loss_eval": train_loss_eval,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "seconds": seconds,
            }
        )
        if verbose:
            print(
                f"epoch {epoch:2d}  loss {train_loss:.4f}  "
                f"train {train_acc * 100:5.1f}%  test {test_acc * 100:5.1f}%  "
                f"{seconds:.1f}s",
                flush=True,
            )

    metrics = {
        "config": {
            "hidden": hidden,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "limit": limit,
        },
        "params": model.n_params,
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "seconds": time.time() - started,
        "history": history,
        "final": {
            "train_acc": history[-1]["train_acc"],
            "test_acc": history[-1]["test_acc"],
            "test_loss": history[-1]["test_loss"],
        },
    }
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="runs/mnist")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    raw = load_mnist(args.data_dir)
    x_train = scale_pixels(raw["x_train"]).reshape(len(raw["x_train"]), -1)
    y_train = one_hot(raw["y_train"])
    x_test = scale_pixels(raw["x_test"]).reshape(len(raw["x_test"]), -1)
    y_test = one_hot(raw["y_test"])

    model, metrics = train_network(
        x_train,
        y_train,
        x_test,
        y_test,
        hidden=args.hidden,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        limit=args.limit or None,
    )

    out = Path(args.out)
    model.save(out / "model.npz")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"saved {out / 'model.npz'}  ({model.n_params:,} parameters)")


if __name__ == "__main__":
    main()
