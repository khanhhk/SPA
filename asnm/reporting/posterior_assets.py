"""Compute and plot ASNM marginal posterior trajectories across the 400 test series."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..msar import fit_models
from ..simulation import BREAK, POST, TRAIN, simulate_scenarios
from ..transition_bank import Bank, filter_bank
from .style import COLORS, configure_matplotlib, number, results_directory, styled_axis


OFFSETS = np.arange(-30, 61)
SCENARIOS = ("stable", "shift", "variance")
SCENARIO_TITLES = {
    "stable": "Kịch bản ổn định",
    "shift": "Điểm gãy tốc độ chuyển",
    "variance": "Sốc phương sai (40 bước)",
}


def _seed_posteriors(seed: int, config: Bank) -> np.ndarray:
    scenarios = simulate_scenarios(seed, include_variance=True)
    _, model = fit_models(scenarios["stable"][0][:TRAIN])
    indices = (BREAK + OFFSETS) - (TRAIN - 1)
    result = np.empty((len(SCENARIOS), len(OFFSETS), 2), dtype=np.float64)
    for i, name in enumerate(SCENARIOS):
        y, _ = scenarios[name]
        posterior, _, _ = filter_bank(y, TRAIN, model, config)
        window = posterior[indices]
        result[i, :, 0] = window[:, 1:, :, :].sum(axis=(1, 2, 3))
        result[i, :, 1] = window[:, :, 1, :].sum(axis=(1, 2))
    return result


def compute_posteriors(results: Path, workers: int = 4) -> pd.DataFrame:
    protocol = json.loads((results / "transition_bank_protocol.json").read_text())
    config = Bank(**protocol["selected"])
    seeds = protocol["test_seeds"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stacked = np.stack(list(pool.map(partial(_seed_posteriors, config=config), seeds)))
    means = stacked.mean(axis=0)
    se = stacked.std(axis=0, ddof=1) / np.sqrt(len(seeds))
    rows = []
    for i, scenario in enumerate(SCENARIOS):
        for j, offset in enumerate(OFFSETS):
            rows.append(
                {
                    "scenario": scenario,
                    "offset": int(offset),
                    "p_fast_mean": float(means[i, j, 0]),
                    "p_fast_se": float(se[i, j, 0]),
                    "p_noise_mean": float(means[i, j, 1]),
                    "p_noise_se": float(se[i, j, 1]),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(results / "transition_bank_posteriors.csv", index=False, float_format="%.10g")
    return frame


def write_macros(frame: pd.DataFrame, results: Path) -> None:
    post = frame.loc[frame.offset.between(0, POST - 1)]
    means = post.groupby("scenario")[["p_fast_mean", "p_noise_mean"]].mean()
    peaks = post.groupby("scenario")[["p_fast_mean", "p_noise_mean"]].max()
    macros = {
        "PostStableFast": number(means.loc["stable", "p_fast_mean"], 3),
        "PostStableNoise": number(means.loc["stable", "p_noise_mean"], 3),
        "PostShiftFast": number(means.loc["shift", "p_fast_mean"], 3),
        "PostShiftNoise": number(means.loc["shift", "p_noise_mean"], 3),
        "PostShiftFastPeak": number(peaks.loc["shift", "p_fast_mean"], 3),
        "PostVarFast": number(means.loc["variance", "p_fast_mean"], 3),
        "PostVarNoise": number(means.loc["variance", "p_noise_mean"], 3),
        "PostVarNoisePeak": number(peaks.loc["variance", "p_noise_mean"], 3),
    }
    lines = [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items()]
    (results / "posterior_values.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_posteriors(frame: pd.DataFrame, results: Path) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.05), sharey=True, layout="constrained")
    fast_color = COLORS["discount"]
    noise_color = COLORS["window"]
    for axis, scenario in zip(axes, SCENARIOS):
        sub = frame.loc[frame.scenario == scenario]
        x = sub.offset.to_numpy()
        if scenario == "variance":
            axis.axvspan(0, POST - 1, color="#f3e8d8", alpha=0.65, zorder=0)
        elif scenario == "shift":
            axis.axvspan(0, x[-1], color="#e2f2ef", alpha=0.55, zorder=0)
        axis.axvline(0, color="#64748b", linewidth=1.0, linestyle=":")
        for col_mean, col_se, color, label, ls in (
            ("p_fast_mean", "p_fast_se", fast_color, r"$P(R_t > 1 \mid y_{1:t})$ (tốc độ cao)", "-"),
            ("p_noise_mean", "p_noise_se", noise_color, r"$P(V_t = 2 \mid y_{1:t})$ (nhiễu $2\sigma$)", "--"),
        ):
            y = sub[col_mean].to_numpy()
            band = 1.96 * sub[col_se].to_numpy()
            axis.fill_between(x, np.clip(y - band, 0, 1), np.clip(y + band, 0, 1), color=color, alpha=0.16)
            axis.plot(x, y, color=color, linewidth=1.8, linestyle=ls, label=label)
        axis.set_title(SCENARIO_TITLES[scenario], loc="left", fontweight="bold", fontsize=10)
        axis.set_xlabel("Số bước tính từ điểm gãy")
        axis.set_xlim(x[0], x[-1])
        axis.set_ylim(0, 1.0)
        styled_axis(axis)
    axes[0].set_ylabel("Xác suất hậu nghiệm biên")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(results / "asnm_posteriors.pdf")
    plt.close(fig)


def build(results: Path | None = None, *, workers: int = 4, recompute: bool = False) -> None:
    results = results or results_directory("asnm")
    csv_path = results / "transition_bank_posteriors.csv"
    if recompute or not csv_path.is_file():
        frame = compute_posteriors(results, workers=workers)
    else:
        frame = pd.read_csv(csv_path)
    write_macros(frame, results)
    plot_posteriors(frame, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    build(workers=args.workers, recompute=args.recompute)
