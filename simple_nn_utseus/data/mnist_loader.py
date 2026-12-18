"""Read label-first MNIST CSVs with or without a named header."""
import csv

import numpy as np

from ._preprocessing import split_validation


def _read_mnist(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        first = next(csv.reader(stream), [])
        if not first:
            raise ValueError(f"Empty MNIST file: {path}")
        stream.seek(0)
        header = first[0].strip().lower() in {"label", "digit", "target", "class"}
        rows = np.loadtxt(stream, delimiter=",", skiprows=int(header), ndmin=2, dtype=np.float32)
    if not rows.size or rows.shape[1] != 785:
        raise ValueError(f"Expected a label and 784 pixels per row: {path}")
    labels, pixels = rows[:, 0], rows[:, 1:]
    if (not np.isfinite(rows).all() or (pixels < 0).any() or (pixels > 255).any()
            or (labels < 0).any() or (labels > 9).any() or (labels != np.floor(labels)).any()):
        raise ValueError(f"Expected labels 0–9 and pixels 0–255: {path}")
    return pixels / 255, labels.astype(np.int64)


def load_mnist_from_csv(train_csv_path, test_csv_path, val_split=0.1, *, seed=42):
    """Return train, validation, and test feature/label pairs."""
    images, labels = _read_mnist(train_csv_path)
    test_images, test_labels = _read_mnist(test_csv_path)
    return (*split_validation(images, labels, val_split, seed), test_images, test_labels)
