"""Train independent DSARF and evaluate rolling one-step forecasts on Hangzhou."""
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.io import loadmat
import torch

from _experiment import download, fit, initialize, parser, save_run
from .model import DSARF


URL = "https://raw.githubusercontent.com/ostadabbas/DSARF/master/DSARF_v0.0/data/hangzhou.mat"
SHA256 = "55891c7e102a8352f3c8022f79bc588ae77a68625a565d79ed8aaadbf8e9202d"


def main():
    cli = parser("dsarf", __doc__, epochs=280, batch_size=19)
    cli.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    cli.add_argument("--regimes", choices=(1, 3), type=int, default=3)
    args = cli.parse_args()
    initialize(args)
    began = monotonic()
    values = loadmat(download(URL, args.data_dir / "hangzhou.mat", SHA256))["tensor"].transpose(1, 2, 0).astype(np.float64)
    if values.shape != (25, 108, 80):
        raise ValueError("Unexpected Hangzhou tensor shape")
    values[values == 0] = np.nan  # The released Hangzhou benchmark encodes missing entries as zero.
    center, scale = np.nanmean(values[:19]), np.nanstd(values[:19])
    y = torch.tensor((values - center) / scale, dtype=torch.float32)
    train, valid, test = y[:19], y[19], y[20:].flatten(0, 1)
    model = DSARF(train, factors=10, regimes=args.regimes)

    def loss(network, indices):
        if network.training:
            return network.loss(train[indices], indices)
        predicted = network.rolling(train[-1, -12:], valid)
        return (predicted[valid.isfinite()] - valid[valid.isfinite()]).square().mean()

    epoch, history = fit(model, torch.arange(len(train)), torch.arange(1), loss, args,
                         learning_rate=0.01, patience=45)
    actual = values[20:].reshape(-1, 80)
    predicted = model.rolling(valid[-12:], test).numpy() * scale + center
    mask = np.isfinite(actual)
    rmse = np.sqrt(np.mean((actual[mask] - predicted[mask])**2))
    metrics = {"RMSE": float(rmse), "NRMSE": float(100 * rmse / np.sqrt(np.mean(actual[mask]**2)))}
    config = {"dataset": "Hangzhou", "data_sha256": SHA256, "factors": 10, "regimes": args.regimes,
              "train_days": 19, "valid_days": 1, "test_days": 5, "lags": [1, 2],
              "observation_scale_standardized": model.observation_scale, "center": float(center),
              "scale": float(scale)}
    save_run(args.output / f"regimes-{args.regimes}" / f"seed-{args.seed}", "dsarf", args,
             model, metrics, {"observed": actual, "predicted": predicted},
             config, epoch, history, began)


if __name__ == "__main__":
    main()
