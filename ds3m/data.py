"""Toy dataset loading, window splitting, and regime metrics for DS³M."""
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from .utils import download


TOY_URL = "https://raw.githubusercontent.com/Sherry-Xu/Deep-Switching-State-Space-Model/master/data/Toy/"
TOY_FILES = {
    "y": "c7ee3289a6ff946b5cf4f781fdc40cbc997e92c9fb10afcafa7d889dac6925a6",
    "d": "676b4e3fb8eee2d7878f1ffbd2e5b800c3df495dadd2ca93dcd5d31c6a1d5324",
}


def load_toy(directory: Path):
    """Download/verify the Toy observations and regime labels."""
    columns = []
    for label, checksum in TOY_FILES.items():
        name = f"simulation_data_nonlinear_{label}.csv"
        path = download(TOY_URL + name, directory / name, checksum)
        columns.append(np.loadtxt(path, delimiter=","))
    y, d = columns
    if y.shape != (2000,) or d.shape != (2001,):
        raise ValueError("Expected 2,000 Toy observations and labels")
    return y, d[1:].astype(np.int64)


def make_splits(y: np.ndarray):
    """Standardize using the training prefix and split 20-step context windows into train/valid/test."""
    # Origins 20-1999. A window target belongs to exactly one split.
    scale, center = float(y[:1020].std()), float(y[:1020].mean())
    normalized = torch.from_numpy(((y - center) / scale).astype(np.float32))
    windows = normalized.unfold(0, 21, 1)[..., None]
    return windows[:1000], windows[1000:1480], windows[1480:], center, scale


def f1_score(truth: np.ndarray, prediction: np.ndarray) -> float:
    scores = []
    for label in (0, 1):
        actual, predicted = truth == label, prediction == label
        denominator = actual.sum() + predicted.sum()
        scores.append(2 * (actual & predicted).sum() / denominator if denominator else 0)
    return float(np.mean(scores))


def align_regimes(truth: np.ndarray, predicted_labels: np.ndarray) -> np.ndarray:
    """Select the label permutation maximizing validation macro-F1."""
    best = max(permutations(range(2)), key=lambda perm: f1_score(truth, np.array(perm)[predicted_labels]))
    return np.array(best)
