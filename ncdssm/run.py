"""Independently train NCDSSM-LL on Bouncing Ball with missing observations."""
from time import monotonic

import torch

from .data import CONTEXT, HORIZON, bouncing_ball, training_batch
from .model import NCDSSMLL
from .utils import build_parser, fit, initialize, save_run


@torch.inference_mode()
def evaluate(model: NCDSSMLL, test, batch_size: int):
    torch.manual_seed(987)
    y, mask = test
    samples, points = [], []
    times = [i / 10 for i in range(CONTEXT)]
    for values, present in zip(y.split(batch_size), mask.split(batch_size)):
        mean, covariance, _, saved = model.filter(
            values[:, :CONTEXT], present, times, sample_auxiliary=False, smoother=True
        )
        samples.append(model.forecast(mean, covariance, HORIZON, draws=50))
        points.append(model.smooth(saved))
    predicted, imputed = torch.cat(samples), torch.cat(points)
    actual = y[:, CONTEXT:]
    metrics = {
        "forecast_mse": float((predicted - actual[:, None]).square().mean()),
        "mean_forecast_mse": float((predicted.mean(1) - actual).square().mean()),
        "imputation_mse": float((imputed - y[:, :CONTEXT]).square()[~mask].mean()),
    }
    return metrics, {
        "observed": actual.numpy(),
        "samples": predicted.numpy(),
        "context": y[:, :CONTEXT].numpy(),
        "mask": mask.numpy(),
        "imputation": imputed.numpy(),
    }


def main() -> None:
    args = build_parser(__doc__, epochs=8, batch_size=50).parse_args()
    initialize(args)
    began = monotonic()

    train_n, valid_n, test_n = 5000, 500, 500
    training = training_batch(bouncing_ball(train_n, 12001))
    validation = training_batch(bouncing_ball(valid_n, 12002))
    test = bouncing_ball(test_n, 12003)
    model = NCDSSMLL()
    epoch, history = fit(model, training, validation, NCDSSMLL.loss, args, learning_rate=0.005, patience=5)
    metrics, predictions = evaluate(model, test, args.batch_size)
    config = {
        "dataset": "Bouncing Ball",
        "data_seeds": [12001, 12002, 12003],
        "counts": [train_n, valid_n, test_n],
        "missing_probability": 0.8,
        "context": CONTEXT,
        "horizon": HORIZON,
        "state_dim": 6,
        "bases": 5,
        "solver": "RK4",
        "integrator_step": 0.05,
        "marginal_draws": 50,
    }
    save_run(
        args.output / f"seed-{args.seed}",
        "ncdssm",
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
