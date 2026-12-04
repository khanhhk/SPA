"""Render the additional tables and DS³M plots used in the graduate report."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from .style import COLORS, configure_matplotlib, number, results_directory, rows_command, styled_axis


NAMES = {"fixed": "Cố định", "discount": "Chiết khấu", "window": "Cửa sổ", "oracle": "Biết ma trận thật"}
SCENARIOS = {"stable": "Ổn định", "shift": "Điểm gãy", "variance": "Sốc phương sai"}


def interval(row) -> str:
    return "[" + number(row.lower, 5) + ", " + number(row.upper, 5) + "]"


def write_tables(summary, results) -> None:
    seeds = []
    ds3m_results = results_directory("ds3m")
    for seed in range(5):
        record = json.loads((ds3m_results / f"seed-{seed}" / "run.json").read_text())
        metrics = record["metrics"]
        seeds.append([str(record["seed"]), number(metrics["1 RMSE"], 3), number(metrics["5 F1 score"], 3)])
    lines = [rows_command("ToySeeds", seeds)]
    deep_rows = []
    for scene, label in SCENARIOS.items():
        for method, name in NAMES.items():
            measured = summary.loc[(scene, 4, method)]
            deep_rows.append(
                [
                    label if method == "fixed" else "",
                    name,
                    number(summary.loc[(scene, 1, method), "crps"]),
                    number(measured.crps),
                    number(measured.brier),
                    number(measured.transition_error),
                ]
            )
    lines.append(rows_command("DeepRows", deep_rows))
    contrasts = []
    for scenario, h, method in (
        ("shift", 1, "discount"),
        ("shift", 1, "window"),
        ("shift", 4, "discount"),
        ("shift", 4, "window"),
        ("shift", 4, "oracle"),
        ("stable", 4, "discount"),
        ("variance", 1, "discount"),
    ):
        row = summary.loc[(scenario, h, method)]
        contrasts.append([SCENARIOS[scenario], str(h), NAMES[method], number(row.delta_crps, 5), interval(row)])
    lines.append(rows_command("DeepContrasts", contrasts))
    sensitivity = pd.read_csv(results / "ds3m-256" / "ds3m_extension_summary.csv").set_index(
        ["scenario", "horizon", "method"]
    )
    sensitivity_rows = []
    for scenario, horizon in (("shift", 1), ("shift", 4), ("stable", 4)):
        small = summary.loc[(scenario, horizon, "discount")]
        large = sensitivity.loc[(scenario, horizon, "discount")]
        sensitivity_rows.append(
            [
                SCENARIOS[scenario],
                str(horizon),
                number(small.delta_crps, 5),
                interval(small),
                number(large.delta_crps, 5),
                interval(large),
            ]
        )
    lines.append(rows_command("ParticleSensitivity", sensitivity_rows))
    (results / "graduate_values.tex").write_text("".join(lines))


def plot_paths(results) -> None:
    paths = pd.read_csv(results / "ds3m_extension_scores.csv.gz")
    means = paths.loc[(paths.scenario == "shift")].groupby(["horizon", "method", "offset"]).crps.mean()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.1, 4.7), layout="constrained")
    for h, axis in zip((1, 4), axes):
        axis.axhline(0, color="#8193a2", linewidth=0.9)
        for method in ("discount", "window", "oracle"):
            delta = (means.loc[(h, method)] - means.loc[(h, "fixed")]).rolling(8, min_periods=3).mean()
            axis.plot(
                delta.index,
                delta,
                color=COLORS[method],
                label=NAMES[method],
                linestyle="--" if method == "oracle" else "-",
                linewidth=1.55,
            )
        axis.set_title(f"Chân trời {h} bước", loc="left", fontweight="bold")
        axis.set_ylabel("Chênh lệch CRPS")
        styled_axis(axis)
    axes[0].legend(loc="lower left", ncol=3, frameon=False)
    axes[-1].set_xlabel("Số bước sau điểm gãy")
    fig.savefig(results / "ds3m_extension.pdf")
    plt.close(fig)


def build(results=None) -> None:
    results = results or results_directory("asnm")
    configure_matplotlib()
    data = pd.read_csv(results / "ds3m_extension_summary.csv").set_index(["scenario", "horizon", "method"])
    write_tables(data, results)
    plot_paths(results)


if __name__ == "__main__":
    build()
