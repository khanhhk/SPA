"""Reproduce the DSARF Hangzhou short-term forecasting evaluation."""

import re

from _reproduction import run_paper, sha256


SOURCE = "https://github.com/ostadabbas/DSARF"
COMMIT = "fd782f0221fb5742f1d7283bad078156f668add5"


def evaluate(run):
    version = run.repo / "DSARF_v0.0"
    plot = version / "plot_results_short_term.py"
    original = plot.read_text()
    changed = re.sub(r",\s*use_line_collection\s*=\s*True", "", original)
    if changed == original:
        raise RuntimeError("Expected the legacy Matplotlib keyword in pinned DSARF source")
    plot.write_text(changed)

    data = "data/hangzhou.mat"
    hashes = {data: sha256(version / data)}
    run.seeded_python(
        "dsarf.py", "-k", "10", "-file", f"./{data}", "-smod", "./checkpoints/hangzhou/short/",
        "-dpath", "./results_hangzhou_short/", "-ID", "hangzhou", "-last", "5",
        "-lag", "1", "2", "-epoch", "1000", "-bs", "25", "-restore", cwd=version,
    )
    values = re.findall(r"Prediction (RMSE|MAPE|NRMSE)\s*[:=]?\s*([0-9.]+)", run.log_text())
    scores = {key: float(value) for key, value in values}
    if set(scores) != {"RMSE", "MAPE", "NRMSE"}:
        raise RuntimeError("DSARF forecast metrics not found in log")
    return scores, hashes


if __name__ == "__main__":
    run_paper("dsarf", __doc__, SOURCE, COMMIT, evaluate)
