"""A three-layer neural network written from scratch with NumPy.

The layout follows Tariq Rashid's *Make Your Own Neural Network*:

    input -> hidden -> output, sigmoid activations, squared error,
    stochastic gradient descent.

Weight matrices use the book's (out, in) convention: ``w1`` is
(hidden, input) and ``w2`` is (output, hidden).  Nothing here comes from
a deep-learning framework; the only dependency is NumPy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["sigmoid", "NeuralNetwork"]


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Logistic function, clipped so extreme inputs never overflow."""
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


class NeuralNetwork:
    """A fully connected network with one hidden layer.

    Parameters
    ----------
    input_nodes, hidden_nodes, output_nodes:
        Layer sizes.  For MNIST: 784, 100, 10.
    learning_rate:
        Step size of gradient descent (the book calls it ``lr``).
    seed:
        Optional seed for reproducible initial weights.
    """

    def __init__(
        self,
        input_nodes: int,
        hidden_nodes: int,
        output_nodes: int,
        learning_rate: float = 0.1,
        seed: int | None = None,
    ) -> None:
        sizes = (input_nodes, hidden_nodes, output_nodes)
        if any(int(n) <= 0 for n in sizes):
            raise ValueError(f"layer sizes must be positive, got {sizes}")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.input_nodes = int(input_nodes)
        self.hidden_nodes = int(hidden_nodes)
        self.output_nodes = int(output_nodes)
        self.lr = float(learning_rate)

        # Uniform weights in +/- 1/sqrt(fan_in), as in the book.
        rng = np.random.default_rng(seed)
        self.w1 = rng.uniform(
            -1 / np.sqrt(self.input_nodes),
            1 / np.sqrt(self.input_nodes),
            (self.hidden_nodes, self.input_nodes),
        )
        self.b1 = np.zeros(self.hidden_nodes)
        self.w2 = rng.uniform(
            -1 / np.sqrt(self.hidden_nodes),
            1 / np.sqrt(self.hidden_nodes),
            (self.output_nodes, self.hidden_nodes),
        )
        self.b2 = np.zeros(self.output_nodes)

    # ------------------------------------------------------------------
    # forward pass
    # ------------------------------------------------------------------
    def forward_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return hidden and output activations for a batch ``(n, input)``."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_nodes:
            raise ValueError(f"expected shape (n, {self.input_nodes}), got {x.shape}")
        hidden = sigmoid(x @ self.w1.T + self.b1)
        output = sigmoid(hidden @ self.w2.T + self.b2)
        return hidden, output

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return hidden and output activations for one sample."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.input_nodes:
            raise ValueError(f"expected {self.input_nodes} inputs, got {x.shape[0]}")
        hidden, output = self.forward_batch(x[None, :])
        return hidden[0], output[0]

    def query(self, x: np.ndarray) -> np.ndarray:
        """Output activations for one sample (the book's ``query``)."""
        return self.forward(x)[1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Class labels for one sample or a batch of samples."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return np.argmax(self.query(x))
        _, output = self.forward_batch(x)
        return np.argmax(output, axis=1)

    # ------------------------------------------------------------------
    # error and gradients
    # ------------------------------------------------------------------
    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        """Squared error ``0.5 * sum((output - target)^2)`` for one sample."""
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        output = self.query(x)
        error = output - y
        return float(0.5 * np.sum(error * error))

    def gradients(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        """Gradients of the squared error for one sample.

        The chain rule is applied in full: the output delta carries the
        sigmoid derivative ``o(1-o)`` and is then propagated through
        ``w2`` into the hidden layer.  (The book's short code drops that
        first factor when computing the hidden error; the derivation in
        the backpropagation chapter is the complete one used here.)
        """
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        hidden, output = self.forward(x)

        delta_out = (output - y) * output * (1.0 - output)
        delta_hidden = (self.w2.T @ delta_out) * hidden * (1.0 - hidden)

        return {
            "w1": np.outer(delta_hidden, x),
            "b1": delta_hidden,
            "w2": np.outer(delta_out, hidden),
            "b2": delta_out,
            "hidden": hidden,
            "output": output,
        }

    def apply_gradients(
        self, grads: dict[str, np.ndarray], scale: float = 1.0
    ) -> None:
        """Subtract ``learning_rate * scale * gradient`` from the weights."""
        step = self.lr * scale
        self.w1 -= step * grads["w1"]
        self.b1 -= step * grads["b1"]
        self.w2 -= step * grads["w2"]
        self.b2 -= step * grads["b2"]

    # ------------------------------------------------------------------
    # learning
    # ------------------------------------------------------------------
    def train(self, x: np.ndarray, y: np.ndarray) -> float:
        """One online gradient-descent step on a single sample."""
        grads = self.gradients(x, y)
        self.apply_gradients(grads)
        return float(0.5 * np.sum((grads["output"] - y) ** 2))

    def train_batch(self, x: np.ndarray, y: np.ndarray) -> float:
        """One gradient-descent step on the mean gradient of a batch."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        hidden, output = self.forward_batch(x)

        error = output - y
        delta_out = error * output * (1.0 - output)
        delta_hidden = (delta_out @ self.w2) * hidden * (1.0 - hidden)

        n = x.shape[0]
        self.w1 -= self.lr * (delta_hidden.T @ x) / n
        self.b1 -= self.lr * delta_hidden.mean(axis=0)
        self.w2 -= self.lr * (delta_out.T @ hidden) / n
        self.b2 -= self.lr * delta_out.mean(axis=0)
        return float(np.mean(0.5 * np.sum(error * error, axis=1)))

    def evaluate(self, x: np.ndarray, y: np.ndarray, batch_size: int = 1000) -> tuple[float, float]:
        """Mean squared error and accuracy over a dataset."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        total_loss = 0.0
        correct = 0
        for start in range(0, len(x), batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            _, output = self.forward_batch(xb)
            error = output - yb
            total_loss += float(0.5 * np.sum(error * error, axis=1).sum())
            correct += int(np.sum(np.argmax(output, axis=1) == np.argmax(yb, axis=1)))
        return total_loss / len(x), correct / len(x)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "input_nodes": self.input_nodes,
            "hidden_nodes": self.hidden_nodes,
            "output_nodes": self.output_nodes,
            "learning_rate": self.lr,
        }
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            meta=np.array(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "NeuralNetwork":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            net = cls(
                meta["input_nodes"],
                meta["hidden_nodes"],
                meta["output_nodes"],
                learning_rate=meta["learning_rate"],
            )
            net.w1 = np.array(data["w1"], dtype=np.float64)
            net.b1 = np.array(data["b1"], dtype=np.float64)
            net.w2 = np.array(data["w2"], dtype=np.float64)
            net.b2 = np.array(data["b2"], dtype=np.float64)
        return net

    @property
    def n_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)
