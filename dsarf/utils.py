"""Training, artifact, download, and probability helpers for DSARF."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PACKAGE_DIR = Path(__file__).resolve().parent


def build_parser(description: str, epochs: int, batch_size: int) -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--epochs", type=int, default=epochs)
    cli.add_argument("--batch-size", type=int, default=batch_size)
    cli.add_argument("--output", type=Path, default=PACKAGE_DIR / "results")
    return cli


def initialize(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)


def sha256(path: Path) -> str:
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def download(url: str, path: Path, digest: str) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected data downloaded from {url}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                output.write(payload)
                output.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    if sha256(path) != digest:
        raise ValueError(f"Unexpected contents of {path}")
    return path


def normal_kl(mean, scale, prior_mean, prior_scale):
    return (
        prior_scale.log()
        - scale.log()
        + ((mean - prior_mean).square() + scale.square()) / (2 * prior_scale.square())
        - 0.5
    )


class Gaussian(nn.Module):
    def __init__(self, inputs: int, dimensions: int, width: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(inputs, width),
            nn.Tanh(),
            nn.Linear(width, 2 * dimensions),
        )

    def forward(self, x: torch.Tensor):
        mean, raw = self.body(x).chunk(2, dim=-1)
        return mean, F.softplus(raw) + 1e-3


def fit(model, train, valid, loss, args, learning_rate: float, *, patience: int = 15, weight_decay: float = 0):
    """Choose the checkpoint by mean validation loss, using fixed validation random draws."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best, checkpoint, history = float("inf"), None, []
    best_epoch = 1
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
        for indices in torch.randperm(len(train)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            error = loss(model, train[indices])
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            train_total += error.item() * len(indices)

        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(72139)
            score = sum(
                loss(model, batch).item() * len(batch) for batch in valid.split(args.batch_size)
            ) / len(valid)
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite validation loss at epoch {epoch}")
        history.append({"epoch": epoch, "train_loss": train_total / len(train), "validation_loss": score})
        if score < best:
            best, checkpoint = score, copy.deepcopy(model.state_dict())
            best_epoch = epoch
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch}: validation loss {score:.6f}", flush=True)
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(checkpoint)
    return best_epoch, history


def save_run(folder: Path, paper: str, args, model, metrics, predictions, config, best_epoch: int, history, began: float):
    if folder.exists():
        raise FileExistsError(f"Run already exists: {folder}")
    folder.mkdir(parents=True)
    weights = folder / "model_weights.pt"
    torch.save(model.state_dict(), weights)
    np.savez_compressed(folder / "predictions.npz", **predictions)
    record = {
        "paper": paper,
        "implementation": "independent",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_epoch": best_epoch,
        "torch": torch.__version__,
        "config": config,
        "metrics": metrics,
        "sha256": {weights.name: sha256(weights)},
        "elapsed_seconds": round(monotonic() - began, 2),
    }
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (folder / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, indent=2), flush=True)
