"""Reproduce the NCDSSM-LL Bouncing Ball evaluation at 80% missingness."""

import os
import shutil

from _reproduction import download_checkpoint, run_paper, sha256


SOURCE = "https://github.com/clear-nus/NCDSSM"
COMMIT = "7212bba9616d81c948f507eef9eb1f7d5cf1954e"
CHECKPOINT_URL = (
    "https://huggingface.co/abdulfatir/NCDSSM/resolve/main/checkpoints/bouncing_ball_0.8_ncdssmll.pt"
)
CHECKPOINT_SHA256 = "97e9d38a205fdf2d7d4a32f0c1160991ecef4e10dd37eaecddda01cdf94e58bc"


def evaluate(run):
    import yaml

    checkpoint = run.repo / "checkpoints/bouncing_ball_0.8_ncdssmll.pt"
    digest = download_checkpoint(checkpoint, CHECKPOINT_URL, CHECKPOINT_SHA256, run.checkpoint)
    run.env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(run.repo / "src"), run.env.get("PYTHONPATH"))))
    run.python("data/bouncing_ball.py")
    dataset = run.repo / "data/bouncing_ball/rv_test.npz"
    data_digest = sha256(dataset)
    run.python("eval_ts.py", "--ckpt", str(checkpoint), "--device", "cpu", "--smooth", "--seed", str(run.seed))
    (results,) = (run.repo / "results").rglob("metrics.yaml")
    with results.open() as handle:
        scores = yaml.safe_load(handle)["test"]
    shutil.copyfile(results, run.output / "author_output.yaml")
    return scores, {checkpoint.name: digest, dataset.name: data_digest}


if __name__ == "__main__":
    run_paper("ncdssm", __doc__, SOURCE, COMMIT, evaluate, external_checkpoint=True)
