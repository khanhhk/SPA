"""Independently train NCDSSM-LL on Bouncing Ball with missing observations."""
from time import monotonic

import numpy as np
import torch

from _experiment import fit, initialize, parser, save_run
from .model import NCDSSMLL


CONTEXT, HORIZON = 100, 200


def bouncing_ball(count, seed):
    """Elastic reflections at ±1, sampled on a 0.1 s grid (paper Appendix C.1)."""
    rng = np.random.default_rng(seed)
    initial = rng.uniform(-1, 1, (count, 1))
    velocity = rng.uniform(0.05, 0.5, (count, 1)) * rng.choice((-1, 1), size=(count, 1))
    time = np.arange(CONTEXT + HORIZON) / 10
    unwrapped = initial + velocity * time
    clean = 1 - np.abs((unwrapped + 1) % 4 - 2)
    noisy = clean + rng.normal(0, 0.05, clean.shape)
    present = rng.random((count, CONTEXT)) >= 0.8
    return torch.tensor(noisy, dtype=torch.float32), torch.from_numpy(present)


def training_batch(data):
    value, mask = data
    return torch.stack((value[:, :CONTEXT], mask), dim=-1)


@torch.inference_mode()
def evaluate(model, test, batch_size):
    torch.manual_seed(987)
    y, mask = test
    samples, points = [], []
    times = [i / 10 for i in range(CONTEXT)]
    for values, present in zip(y.split(batch_size), mask.split(batch_size)):
        mean, covariance, _, saved = model.filter(values[:, :CONTEXT], present, times,
                                                   sample_auxiliary=False, smoother=True)
        samples.append(model.forecast(mean, covariance, HORIZON, draws=50))
        points.append(model.smooth(saved))
    predicted, imputed = torch.cat(samples), torch.cat(points)
    actual = y[:, CONTEXT:]
    metrics = {
        "forecast_mse": float((predicted - actual[:, None]).square().mean()),
        "mean_forecast_mse": float((predicted.mean(1) - actual).square().mean()),
        "imputation_mse": float((imputed - y[:, :CONTEXT]).square()[~mask].mean()),
    }
    return metrics, {"observed": actual.numpy(), "samples": predicted.numpy(),
                     "context": y[:, :CONTEXT].numpy(), "mask": mask.numpy(), "imputation": imputed.numpy()}


def main():
    args = parser("ncdssm", __doc__, epochs=8, batch_size=50).parse_args()
    initialize(args)
    began = monotonic()
    train_n, valid_n, test_n = 5000, 500, 500
    training = training_batch(bouncing_ball(train_n, 12001))
    validation = training_batch(bouncing_ball(valid_n, 12002))
    test = bouncing_ball(test_n, 12003)
    model = NCDSSMLL()
    epoch, history = fit(model, training, validation, NCDSSMLL.loss, args,
                         learning_rate=0.005, patience=5)
    metrics, predictions = evaluate(model, test, args.batch_size)
    config = {"dataset": "Bouncing Ball", "data_seeds": [12001, 12002, 12003],
              "counts": [train_n, valid_n, test_n], "missing_probability": 0.8,
              "context": CONTEXT, "horizon": HORIZON, "state_dim": 6, "bases": 5,
              "solver": "RK4", "integrator_step": 0.05, "marginal_draws": 50}
    save_run(args.output / f"seed-{args.seed}", "ncdssm", args, model, metrics, predictions,
             config, epoch, history, began)


if __name__ == "__main__":
    main()
