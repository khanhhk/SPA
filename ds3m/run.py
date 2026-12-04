"""Train and evaluate the independent DS³M on the published Toy observations."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .data import TOY_FILES, align_regimes, f1_score, load_toy, make_splits
from .model import DS3M
from .utils import PACKAGE_DIR, build_parser, fit, initialize, save_run


@torch.inference_mode()
def predict(model: DS3M, windows: torch.Tensor):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(741)
        parts = [model.forecast(batch[:, :-1], draws=64) for batch in windows.split(16)]
    return tuple(torch.cat(column).numpy() for column in zip(*parts))


def main() -> None:
    cli = build_parser(__doc__, epochs=100, batch_size=64)
    cli.add_argument("--data-dir", type=Path, default=PACKAGE_DIR / "data")
    args = cli.parse_args()
    initialize(args)
    began = monotonic()

    model = DS3M()
    y, d = load_toy(args.data_dir)
    train, valid, test, center, scale = make_splits(y)
    epoch, history = fit(model, train, valid, DS3M.loss, args, learning_rate=0.002)

    # Labels are used after training, to align regime names on validation and to score test.
    _, validation_probability = predict(model, valid)
    mapping = align_regimes(d[1020:1500], validation_probability.argmax(1))
    samples, probability = predict(model, test)
    samples = samples * scale + center
    predicted = samples.mean(1)
    regimes = mapping[probability.argmax(1)]
    metrics = {
        "1 RMSE": float(np.sqrt(np.mean((predicted - y[1500:]) ** 2))),
        "5 F1 score": f1_score(d[1500:], regimes),
    }
    config = {
        "model": {"hidden": 10, "latent": 2, "regimes": 2},
        "dataset": "Toy",
        "data_sha256": TOY_FILES,
        "window": 20,
        "split": [1000, 480, 500],
        "center": center,
        "scale": scale,
        "regime_mapping": mapping.tolist(),
    }
    save_run(
        args.output / f"seed-{args.seed}",
        "ds3m",
        args,
        model,
        metrics,
        {
            "observed": y[1500:],
            "predicted": predicted,
            "samples": samples,
            "regime": d[1500:],
            "predicted_regime": regimes,
            "regime_probability": probability,
        },
        config,
        epoch,
        history,
        began,
    )


if __name__ == "__main__":
    main()
