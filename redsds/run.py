"""Train independent RED-SDS on the eight Exchange Rate forecasting series."""
import json
from pathlib import Path
import tarfile
from time import monotonic

import numpy as np
import pandas as pd
import torch

from _experiment import download, fit, initialize, parser, save_run
from .model import REDSDS


URL = ("https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/"
       "mv_release/datasets/exchange_rate_nips.tar.gz")
SHA256 = "83f3cf364ae7854b0a74ef9825c47b8314896de820de877fd466cdffd94027d1"
CONTEXT, HORIZON = 124, 30
QUANTILES = np.arange(1, 10) / 10


def load_dataset(path):
    with tarfile.open(path, mode="r:gz") as archive:
        train_member = archive.extractfile("exchange_rate_nips/train/train.json")
        test_member = archive.extractfile("exchange_rate_nips/test/test.json")
        train = [json.loads(row) for row in train_member]
        test = [json.loads(row) for row in test_member]
    if len(train) != 8 or len(test) != 40:
        raise ValueError("Expected 8 series and 40 rolling holdouts")
    return train, test


def calendar(start, length):
    dates = pd.bdate_range(start, periods=length)
    week = 2 * np.pi * dates.dayofweek.to_numpy() / 5
    year = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    return np.stack((np.sin(week), np.cos(week), np.sin(year), np.cos(year)), axis=-1)


def feature_windows(entries, begin, end, stride):
    rows = []
    for i, entry in enumerate(entries):
        y = np.array(entry["target"])
        time = calendar(entry["start"], len(y))
        for t in range(begin, end - CONTEXT + 1, stride):
            segment = y[t:t + CONTEXT]
            normalized = (segment - segment.mean()) / max(segment.std(), 1e-4)
            rows.append(np.column_stack((normalized, time[t:t + CONTEXT], np.full(CONTEXT, i))))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def evaluate(model, windows, draws):
    observations, context, features, centers, scales = [], [], [], [], []
    for entry in windows:
        y = np.array(entry["target"])
        observed = y[-CONTEXT - HORIZON:-HORIZON]
        center, scale = observed.mean(), max(observed.std(), 1e-4)
        observations.append(y[-HORIZON:])
        context.append((observed - center) / scale)
        features.append(calendar(entry["start"], len(y))[-CONTEXT - HORIZON:])
        centers.append(center)
        scales.append(scale)
    y = torch.tensor(np.stack(context), dtype=torch.float32)[..., None]
    time = torch.tensor(np.stack(features), dtype=torch.float32)
    ids = torch.arange(len(y)) % 8
    torch.manual_seed(753)
    model.temperature = 1.0
    predictions = [model.forecast(y[i:i+4], time[i:i+4], ids[i:i+4], draws) for i in range(0, len(y), 4)]
    samples = torch.cat(predictions).numpy() * np.array(scales)[:, None, None] + np.array(centers)[:, None, None]
    actual = np.stack(observations)
    forecast_quantiles = np.quantile(samples, QUANTILES, axis=1)
    residual = actual - forecast_quantiles
    q = QUANTILES[:, None, None]
    weighted = 2 * np.maximum(q * residual, (q - 1) * residual).sum(axis=(1, 2)) / np.abs(actual).sum()
    return {"mean_weighted_quantile_loss": float(weighted.mean())}, {
        "observed": actual, "samples": samples, "quantiles": forecast_quantiles,
    }


def main():
    cli = parser("redsds", __doc__, epochs=20, batch_size=50)
    cli.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    cli.add_argument("--draws", type=int, default=100)
    args = cli.parse_args()
    initialize(args)
    began = monotonic()
    train, test = load_dataset(download(URL, args.data_dir / "exchange_rate_nips.tar.gz", SHA256))
    cut = len(train[0]["target"]) - 150
    training = feature_windows(train, 0, cut, stride=24)
    validation = feature_windows(train, cut - CONTEXT + 24, cut + 150, stride=24)
    model = REDSDS()
    epoch, history = fit(model, training, validation, REDSDS.loss, args, learning_rate=0.002,
                         patience=8, weight_decay=1e-5)
    metrics, predictions = evaluate(model, test, args.draws)
    config = {"dataset": "Exchange Rate (NIPS)", "data_sha256": SHA256, "context": CONTEXT,
              "horizon": HORIZON, "windows": len(test), "train_windows": len(training),
              "validation_windows": len(validation), "draws": args.draws, "regimes": 2,
              "latent": 2, "max_duration": 20, "temperature": 1.0}
    save_run(args.output / f"seed-{args.seed}", "redsds", args, model, metrics, predictions,
             config, epoch, history, began)


if __name__ == "__main__":
    main()
