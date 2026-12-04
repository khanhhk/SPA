"""Exchange Rate (NIPS) dataset loading, calendar features, and quantile metrics for RED-SDS."""
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
import torch

from .utils import download


URL = (
    "https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/"
    "mv_release/datasets/exchange_rate_nips.tar.gz"
)
SHA256 = "83f3cf364ae7854b0a74ef9825c47b8314896de820de877fd466cdffd94027d1"
CONTEXT, HORIZON = 124, 30
QUANTILES = np.arange(1, 10) / 10


def load_dataset(data_dir: Path):
    path = download(URL, data_dir / "exchange_rate_nips.tar.gz", SHA256)
    with tarfile.open(path, mode="r:gz") as archive:
        train_member = archive.extractfile("exchange_rate_nips/train/train.json")
        test_member = archive.extractfile("exchange_rate_nips/test/test.json")
        train = [json.loads(row) for row in train_member]
        test = [json.loads(row) for row in test_member]
    if len(train) != 8 or len(test) != 40:
        raise ValueError("Expected 8 series and 40 rolling holdouts")
    return train, test


def calendar(start: str, length: int) -> np.ndarray:
    dates = pd.bdate_range(start, periods=length)
    week = 2 * np.pi * dates.dayofweek.to_numpy() / 5
    year = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    return np.stack((np.sin(week), np.cos(week), np.sin(year), np.cos(year)), axis=-1)


def feature_windows(entries, begin: int, end: int, stride: int) -> torch.Tensor:
    rows = []
    for i, entry in enumerate(entries):
        y = np.array(entry["target"])
        time = calendar(entry["start"], len(y))
        for t in range(begin, end - CONTEXT + 1, stride):
            segment = y[t : t + CONTEXT]
            normalized = (segment - segment.mean()) / max(segment.std(), 1e-4)
            rows.append(np.column_stack((normalized, time[t : t + CONTEXT], np.full(CONTEXT, i))))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def weighted_quantile_loss(actual: np.ndarray, samples: np.ndarray):
    forecast_quantiles = np.quantile(samples, QUANTILES, axis=1)
    residual = actual - forecast_quantiles
    q = QUANTILES[:, None, None]
    weighted = 2 * np.maximum(q * residual, (q - 1) * residual).sum(axis=(1, 2)) / np.abs(actual).sum()
    return float(weighted.mean()), forecast_quantiles
