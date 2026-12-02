"""Retrain DS³M on Toy and export the weights used by the discounted-count comparison."""

import csv
import shutil

from _reproduction import run_paper, sha256


SOURCE = "https://github.com/Sherry-Xu/Deep-Switching-State-Space-Model"
COMMIT = "f649ee04f63a32aff6fde9be19f384de187e249a"


def evaluate(run):
    dataset = run.repo / "data/Toy/simulation_data_nonlinear_y.csv"
    data_digest = sha256(dataset)
    run.python("-u", "main.py", "-p", "Toy", "--train", "--seed", str(run.seed))
    author_output = run.repo / "results/outputs/outputs_generated.csv"
    with author_output.open(newline="") as handle:
        scores = {row["Metrics"]: float(row["value"]) for row in csv.DictReader(handle)
                  if row["Problem"] == "Toy"}
    if "1 RMSE" not in scores:
        raise RuntimeError("DS³M Toy forecast RMSE missing")
    shutil.copyfile(author_output, run.output / "author_output.csv")
    shutil.copyfile(run.repo / "figures/Toy_Prediction.png", run.output / "forecast.png")

    export_model = (
        "import torch\nimport sys\n"
        "checkpoint = torch.load(sys.argv[1], map_location='cpu', weights_only=True)\n"
        "torch.save(checkpoint['model_state_dict'], sys.argv[2])\n"
    )
    model_weights = run.output / "model_weights.pt"
    run.python("-c", export_model, "results/checkpoints/Toy/best.tar", str(model_weights))
    return scores, {dataset.name: data_digest, model_weights.name: sha256(model_weights)}


if __name__ == "__main__":
    run_paper("ds3m", __doc__, SOURCE, COMMIT, evaluate)
