"""Train independent DSARF and evaluate rolling one-step forecasts on Hangzhou."""
from pathlib import Path
from time import monotonic

import torch

from .data import SHA256, compute_metrics, load_hangzhou
from .model import DSARF
from .utils import PACKAGE_DIR, build_parser, fit, initialize, save_run


def main() -> None:
    cli = build_parser(__doc__, epochs=280, batch_size=19)
    cli.add_argument("--data-dir", type=Path, default=PACKAGE_DIR / "data")
    cli.add_argument("--regimes", choices=(1, 3), type=int, default=3)
    args = cli.parse_args()
    initialize(args)
    began = monotonic()

    train, valid, test, actual, center, scale = load_hangzhou(args.data_dir)
    model = DSARF(train, factors=10, regimes=args.regimes)

    def loss(network, indices):
        if network.training:
            return network.loss(train[indices], indices)
        predicted = network.rolling(train[-1, -12:], valid)
        return (predicted[valid.isfinite()] - valid[valid.isfinite()]).square().mean()

    epoch, history = fit(
        model,
        torch.arange(len(train)),
        torch.arange(1),
        loss,
        args,
        learning_rate=0.01,
        patience=45,
    )
    predicted = model.rolling(valid[-12:], test).numpy() * scale + center
    metrics = compute_metrics(actual, predicted)
    config = {
        "dataset": "Hangzhou",
        "data_sha256": SHA256,
        "factors": 10,
        "regimes": args.regimes,
        "train_days": 19,
        "valid_days": 1,
        "test_days": 5,
        "lags": [1, 2],
        "observation_scale_standardized": model.observation_scale,
        "center": center,
        "scale": scale,
    }
    save_run(
        args.output / f"regimes-{args.regimes}" / f"seed-{args.seed}",
        "dsarf",
        args,
        model,
        metrics,
        {"observed": actual, "predicted": predicted},
        config,
        epoch,
        history,
        began,
    )


if __name__ == "__main__":
    main()
