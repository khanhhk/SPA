"""Train and evaluate the independent DS³M on the published Toy observations."""
from itertools import permutations
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from _experiment import download, fit, initialize, parser, save_run
from .model import DS3M


TOY_URL = "https://raw.githubusercontent.com/Sherry-Xu/Deep-Switching-State-Space-Model/master/data/Toy/"
TOY_FILES = {
    "y": "c7ee3289a6ff946b5cf4f781fdc40cbc997e92c9fb10afcafa7d889dac6925a6",
    "d": "676b4e3fb8eee2d7878f1ffbd2e5b800c3df495dadd2ca93dcd5d31c6a1d5324",
}


def toy(directory):
    columns = []
    for label, checksum in TOY_FILES.items():
        name = f"simulation_data_nonlinear_{label}.csv"
        path = download(TOY_URL + name, directory / name, checksum)
        columns.append(np.loadtxt(path, delimiter=","))
    y, d = columns
    if y.shape != (2000,) or d.shape != (2001,):
        raise ValueError("Expected 2,000 Toy observations and labels")
    return y, d[1:].astype(np.int64)


def f1(truth, prediction):
    scores = []
    for label in (0, 1):
        actual, predicted = truth == label, prediction == label
        denominator = actual.sum() + predicted.sum()
        scores.append(2 * (actual & predicted).sum() / denominator if denominator else 0)
    return float(np.mean(scores))


@torch.inference_mode()
def predict(model, windows):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(741)
        parts = [model.forecast(batch[:, :-1], draws=64) for batch in windows.split(16)]
    return tuple(torch.cat(column).numpy() for column in zip(*parts))


def main():
    cli = parser("ds3m", __doc__, epochs=100, batch_size=64)
    cli.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    args = cli.parse_args()
    initialize(args)
    began = monotonic()
    model = DS3M()
    y, d = toy(args.data_dir)
    # Origins 20–1999. A window target belongs to exactly one split.
    # Labels are used after training, to align regime names on validation and to score test.
    scale, center = y[:1020].std(), y[:1020].mean()
    normalized = torch.from_numpy(((y - center) / scale).astype(np.float32))
    windows = normalized.unfold(0, 21, 1)[..., None]
    train, valid, test = windows[:1000], windows[1000:1480], windows[1480:]
    epoch, history = fit(model, train, valid, DS3M.loss, args, learning_rate=0.002)
    _, validation_probability = predict(model, valid)
    mapping = np.array(max(permutations(range(2)),
                           key=lambda p: f1(d[1020:1500], np.array(p)[validation_probability.argmax(1)])))
    samples, probability = predict(model, test)
    samples = samples * scale + center
    predicted = samples.mean(1)
    regimes = mapping[probability.argmax(1)]
    metrics = {"1 RMSE": float(np.sqrt(np.mean((predicted - y[1500:])**2))),
               "5 F1 score": f1(d[1500:], regimes)}
    config = {"model": {"hidden": 10, "latent": 2, "regimes": 2}, "dataset": "Toy",
              "data_sha256": TOY_FILES, "window": 20, "split": [1000, 480, 500],
              "center": float(center), "scale": float(scale), "regime_mapping": mapping.tolist()}
    save_run(args.output / f"seed-{args.seed}", "ds3m", args, model, metrics,
             {"observed": y[1500:], "predicted": predicted, "samples": samples,
              "regime": d[1500:], "predicted_regime": regimes, "regime_probability": probability},
             config, epoch, history, began)


if __name__ == "__main__":
    main()
