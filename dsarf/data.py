"""Hangzhou metro dataset loading and forecasting metrics for DSARF."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from .utils import download


URL = "https://raw.githubusercontent.com/ostadabbas/DSARF/master/DSARF_v0.0/data/hangzhou.mat"
SHA256 = "55891c7e102a8352f3c8022f79bc588ae77a68625a565d79ed8aaadbf8e9202d"


def load_hangzhou(data_dir: Path):
    """Load, mark zeros as missing, standardize on 19 train days, and split into train/valid/test."""
    path = download(URL, data_dir / "hangzhou.mat", SHA256)
    values = loadmat(path)["tensor"].transpose(1, 2, 0).astype(np.float64)
    if values.shape != (25, 108, 80):
        raise ValueError("Unexpected Hangzhou tensor shape")
    values[values == 0] = np.nan  # The released Hangzhou benchmark encodes missing entries as zero.
    center, scale = float(np.nanmean(values[:19])), float(np.nanstd(values[:19]))
    normalized = torch.tensor((values - center) / scale, dtype=torch.float32)
    train, valid, test = normalized[:19], normalized[19], normalized[20:].flatten(0, 1)
    actual = values[20:].reshape(-1, 80)
    return train, valid, test, actual, center, scale


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(actual)
    rmse = float(np.sqrt(np.mean((actual[mask] - predicted[mask]) ** 2)))
    nrmse = float(100 * rmse / np.sqrt(np.mean(actual[mask] ** 2)))
    return {"RMSE": rmse, "NRMSE": nrmse}
