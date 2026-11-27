"""MNIST loading and preprocessing.

The IDX files are the ones Yann LeCun's page distributes.  They are not
committed to this repository; ``load_mnist`` downloads them on first use.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

__all__ = ["load_mnist", "scale_pixels", "one_hot", "download_mnist"]

MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def download_mnist(data_dir: str | Path = "data") -> Path:
    """Download the four IDX files into ``data_dir`` if they are missing."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = data_dir / name
        if target.exists() and target.stat().st_size > 0:
            continue
        last_error: Exception | None = None
        for mirror in MIRRORS:
            try:
                print(f"downloading {name} ...", flush=True)
                urllib.request.urlretrieve(mirror + name, target)
                last_error = None
                break
            except Exception as exc:  # try the next mirror
                last_error = exc
                target.unlink(missing_ok=True)
        if last_error is not None:
            raise RuntimeError(f"could not download {name}") from last_error
    return data_dir


def _read_idx(path: Path) -> np.ndarray:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        magic = struct.unpack(">I", fh.read(4))[0]
        # IDX header: 2 zero bytes, one data-type byte, one dimension byte.
        if magic >> 16 != 0:
            raise ValueError(f"{path} is not an IDX image/label file")
        dtype_code, ndim = (magic >> 8) & 0xFF, magic & 0xFF
        if dtype_code != 0x08 or ndim not in (1, 3):
            raise ValueError(f"{path}: unsupported IDX type {dtype_code}/{ndim}D")
        dims = struct.unpack(">" + "I" * ndim, fh.read(4 * ndim))
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    if data.size != int(np.prod(dims)):
        raise ValueError(f"{path}: expected {np.prod(dims)} bytes, got {data.size}")
    return data.reshape(dims) if ndim > 1 else data


def load_mnist(data_dir: str | Path = "data", download_if_missing: bool = True) -> dict[str, np.ndarray]:
    """Return ``x_train, y_train, x_test, y_test`` as uint8 arrays."""
    data_dir = Path(data_dir)
    if download_if_missing:
        download_mnist(data_dir)
    x_train = _read_idx(data_dir / "train-images-idx3-ubyte.gz")
    y_train = _read_idx(data_dir / "train-labels-idx1-ubyte.gz")
    x_test = _read_idx(data_dir / "t10k-images-idx3-ubyte.gz")
    y_test = _read_idx(data_dir / "t10k-labels-idx1-ubyte.gz")
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
    }


def scale_pixels(images: np.ndarray) -> np.ndarray:
    """Map 0..255 to 0.01..1.0, avoiding the saturated ends of sigmoid."""
    return np.asarray(images, dtype=np.float64) / 255.0 * 0.99 + 0.01


def one_hot(labels: np.ndarray, classes: int = 10) -> np.ndarray:
    """Targets of 0.01 / 0.99, the book's convention."""
    labels = np.asarray(labels, dtype=np.int64)
    targets = np.full((labels.size, classes), 0.01)
    targets[np.arange(labels.size), labels] = 0.99
    return targets
