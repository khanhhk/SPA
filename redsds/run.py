"""Train independent RED-SDS on the eight Exchange Rate forecasting series."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .data import CONTEXT, HORIZON, SHA256, calendar, feature_windows, load_dataset, weighted_quantile_loss
from .model import REDSDS
from .utils import PACKAGE_DIR, build_parser, fit, initialize, save_run


def evaluate(model: REDSDS, windows, draws: int):
    observations, context, features, centers, scales = [], [], [], [], []
    for entry in windows:
        y = np.array(entry["target"])
        observed = y[-CONTEXT - HORIZON : -HORIZON]
        center, scale = observed.mean(), max(observed.std(), 1e-4)
        observations.append(y[-HORIZON:])
        context.append((observed - center) / scale)
        features.append(calendar(entry["start"], len(y))[-CONTEXT - HORIZON :])
        centers.append(center)
        scales.append(scale)
    y = torch.tensor(np.stack(context), dtype=torch.float32)[..., None]
    time = torch.tensor(np.stack(features), dtype=torch.float32)
    ids = torch.arange(len(y)) % 8
    torch.manual_seed(753)
    model.temperature = 1.0
    predictions = [model.forecast(y[i : i + 4], time[i : i + 4], ids[i : i + 4], draws) for i in range(0, len(y), 4)]
    samples = torch.cat(predictions).numpy() * np.array(scales)[:, None, None] + np.array(centers)[:, None, None]
    actual = np.stack(observations)
    loss_value, forecast_quantiles = weighted_quantile_loss(actual, samples)
    return {"mean_weighted_quantile_loss": loss_value}, {
        "observed": actual,
        "samples": samples,
        "quantiles": forecast_quantiles,
    }


def main() -> None:
    cli = build_parser(__doc__, epochs=20, batch_size=50)
    cli.add_argument("--data-dir", type=Path, default=PACKAGE_DIR / "data")
    cli.add_argument("--draws", type=int, default=100)
    args = cli.parse_args()
    initialize(args)
    began = monotonic()

    train, test = load_dataset(args.data_dir)
    cut = len(train[0]["target"]) - 150
    training = feature_windows(train, 0, cut, stride=24)
    validation = feature_windows(train, cut - CONTEXT + 24, cut + 150, stride=24)
    model = REDSDS()
    epoch, history = fit(
        model,
        training,
        validation,
        REDSDS.loss,
        args,
        learning_rate=0.002,
        patience=8,
        weight_decay=1e-5,
    )
    metrics, predictions = evaluate(model, test, args.draws)
    config = {
        "dataset": "Exchange Rate (NIPS)",
        "data_sha256": SHA256,
        "context": CONTEXT,
        "horizon": HORIZON,
        "windows": len(test),
        "train_windows": len(training),
        "validation_windows": len(validation),
        "draws": args.draws,
        "regimes": 2,
        "latent": 2,
        "max_duration": 20,
        "temperature": 1.0,
    }
    save_run(
        args.output / f"seed-{args.seed}",
        "redsds",
        args,
        model,
        metrics,
        predictions,
        config,
        epoch,
        history,
        began,
    )


if __name__ == "__main__":
    main()
