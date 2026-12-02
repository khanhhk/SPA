"""Generate report assets from the independently evaluated MS-AR experiment."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build_graduate_assets import rows_command
from .build_report_assets import LABELS, asset_parser, number, results_directory, styled_axis


MODEL_NAMES = {**LABELS, "speed_only": "Chỉ đổi tốc độ", "scale_only": "Chỉ đổi nhiễu",
               "bank": "ASNM"}
MODEL_ORDER = ("ar", "fixed", "cumulative", "window", "discount", "speed_only",
               "scale_only", "bank", "oracle")
REFERENCES = ("fixed", "discount", "window", "ar")


def main(results):
    summary = pd.read_csv(results / "transition_bank_summary.csv").set_index(["scenario", "horizon", "model"])
    contrasts = (pd.read_csv(results / "transition_bank_ci.csv")
                 .set_index(["scenario", "horizon", "reference"]).sort_index())
    columns = [(scenario, h) for scenario in ("stable", "shift", "variance") for h in (1, 4)]
    eligible = summary.drop(index="oracle", level="model")
    best = eligible.crps.groupby(level=["scenario", "horizon"]).min()
    rows = []
    for model in MODEL_ORDER:
        row = [MODEL_NAMES[model]]
        for scenario, h in columns:
            crps = summary.loc[(scenario, h, model), "crps"]
            value = number(crps)
            if model != "oracle" and crps == best.loc[(scenario, h)]:
                value = rf"\textbf{{{value}}}"
            row.append(value)
        rows.append(row)
    changes = {
        "BankShiftGain": ("shift", "fixed"), "BankDiscountGain": ("shift", "discount"),
        "BankWindowGain": ("shift", "window"), "BankVarianceGain": ("variance", "fixed"),
        "BankStableCost": ("stable", "fixed"),
    }
    definitions = [rows_command("BankScoreRows", rows)]
    for command, (scenario, reference) in changes.items():
        percent = abs(contrasts.loc[(scenario, 4, reference), "relative_delta"]) * 100
        definitions.append(rf"\newcommand{{\{command}}}{{{number(percent, 2)}}}" + "\n")
    (results / "transition_bank.tex").write_text("".join(definitions), encoding="utf-8")

    data = contrasts.loc[("shift", 4)].loc[list(REFERENCES)]
    offsets = np.arange(len(data))
    point = data.mean_delta.to_numpy()
    errors = np.vstack((point - data.ci_lower, data.ci_upper - point))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axis = plt.subplots(figsize=(7.6, 2.6), layout="constrained")
    axis.axvline(0, color="#64748b", linewidth=1, linestyle=":")
    axis.errorbar(point, offsets, xerr=errors, fmt="o", color="#057b72", capsize=4)
    axis.set_yticks(offsets, ["Ma trận cố định", "Chiết khấu", "Cửa sổ trượt", "AR(1)"])
    axis.set_xlabel("CRPS của ASNM trừ CRPS của đối chứng")
    axis.invert_yaxis()
    styled_axis(axis)
    fig.savefig(results / "transition_bank.pdf")
    plt.close(fig)


if __name__ == "__main__":
    args = asset_parser(__doc__).parse_args()
    main(results_directory("asnm", args.recorded))
