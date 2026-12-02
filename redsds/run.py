"""Reproduce the RED-SDS Exchange Rate forecasting evaluation."""

import re

from _reproduction import download_checkpoint, run_paper


SOURCE = "https://github.com/abdulfatir/REDSDS"
COMMIT = "74885285e825ecf8a3aaf9b68df802b22f5cebdb"
CHECKPOINT_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1FTWkF7U0o1SjA-CNDFezp2mqaTAkoyO8&export=download&confirm=t"
)
CHECKPOINT_SHA256 = "94266b37b96c9b939de35b75aff5d39eba955ee1d0b051aed4b2d535f839bdf3"


def evaluate(run):
    checkpoint = run.repo / "exchange_rate_nips.pt"
    digest = download_checkpoint(checkpoint, CHECKPOINT_URL, CHECKPOINT_SHA256, run.checkpoint)
    run.seeded_python("reevaluate.py", "--ckpt", checkpoint.name, "--dev", "cpu", disable_onnx=True)
    match = re.search(r"^exchange_rate_nips ([0-9.]+)$", run.log_text(), re.MULTILINE)
    if match is None:
        raise RuntimeError("RED-SDS forecast metric not found")
    return {"mean_weighted_quantile_loss": float(match[1])}, {checkpoint.name: digest}


if __name__ == "__main__":
    run_paper("redsds", __doc__, SOURCE, COMMIT, evaluate, external_checkpoint=True)
