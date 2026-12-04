"""Create the figures, result tables and verified numeric macros for the report."""
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import YearLocator, DateFormatter
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "ar": "AR(1)", "fixed": "MS-AR cố định", "cumulative": "MS-AR tích lũy",
    "window": "MS-AR cửa sổ", "discount": "MS-AR chiết khấu", "oracle": "MS-AR biết $P_t$",
}
COLORS = {"fixed": "#334155", "window": "#b45309", "discount": "#057b72", "oracle": "#365db5"}
MODELS = tuple(LABELS)


def results_directory(component):
    return REPO_ROOT / component / "results" / "independent"


def styled_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#a4b4c0")
    axis.grid(axis="y", color="#e3ebf0", linewidth=0.8)
    axis.set_axisbelow(True)


def synthetic_figure(results):
    data = pd.read_csv(results / "synthetic_scores.csv.gz")
    shift = data.loc[(data.scenario == "shift") & (data.horizon == 4) & data.offset.between(-35, 60)]
    means = shift.groupby(["model", "offset"])[["crps", "p00", "p11"]].mean()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 4.5), sharex=True, layout="constrained")
    for method in ("fixed", "discount", "window", "oracle"):
        curve = means.loc[method]
        persistence = (curve.p00 + curve.p11) / 2
        label = "Ma trận thật" if method == "oracle" else LABELS[method]
        top.plot(curve.index, persistence, label=label, color=COLORS[method],
                 linewidth=1.8, linestyle="--" if method == "oracle" else "-")
    top.legend(ncol=2, frameon=False, loc="lower left")
    top.set_ylabel("Xác suất ở lại trung bình")
    top.set_title("Ước lượng độ bền của chế độ", loc="left", fontweight="bold")
    bottom.axhline(0, color="#8394a4", linewidth=1)
    fixed = means.loc["fixed"].crps
    for method in ("discount", "window", "oracle"):
        improvement = (means.loc[method].crps - fixed).rolling(8, min_periods=1).mean()
        bottom.plot(improvement.index, improvement, label=LABELS[method], color=COLORS[method],
                    linewidth=1.8, linestyle="--" if method == "oracle" else "-")
    bottom.set_title("CRPS tại h=4 so với MS-AR cố định", loc="left", fontweight="bold")
    bottom.set_ylabel("Chênh lệch CRPS")
    bottom.set_xlabel("Số bước tính từ điểm gãy")
    bottom.legend(ncol=3, frameon=False, loc="lower left")
    for axis in (top, bottom):
        styled_axis(axis)
        axis.axvline(0, color="#8799a7", linestyle=":", linewidth=1.2)
        axis.set_xlim(-35, 60)
    fig.savefig(results / "synthetic_forecast.pdf")
    plt.close(fig)


def gdp_figure(results):
    data = pd.read_csv(results / "gdp_scores.csv")
    data = data.loc[data.horizon == 4]
    candidate = data.loc[data.model == "discount"].copy()
    dates = pd.PeriodIndex(candidate.target, freq="Q").to_timestamp()
    fixed = data.loc[data.model == "fixed"]
    if not candidate.target.reset_index(drop=True).equals(fixed.target.reset_index(drop=True)):
        raise ValueError("GDP forecasts must share target dates")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 4.4), sharex=True, layout="constrained")
    top.fill_between(dates, candidate.low90, candidate.high90, alpha=0.19, color=COLORS["discount"],
                     label="Khoảng dự báo 90%")
    top.plot(dates, candidate.actual, color="#172b42", linewidth=1.15, label="GDP quan sát")
    top.plot(dates, candidate["mean"], color=COLORS["discount"], linewidth=1.2, label="Trung bình dự báo")
    top.set_title("Dự báo tăng trưởng GDP Mỹ trước 4 quý", loc="left", fontweight="bold")
    top.set_ylabel("Tăng trưởng quý (%)")
    top.legend(frameon=False, ncol=3, loc="lower right")
    delta = candidate.crps.to_numpy() - fixed.crps.to_numpy()
    bottom.axhline(0, color="#8394a4", linewidth=1)
    bottom.plot(dates, np.cumsum(delta), color=COLORS["discount"], linewidth=1.8)
    bottom.set_title("Chênh lệch CRPS tích lũy so với MS-AR cố định", loc="left", fontweight="bold")
    bottom.set_ylabel("Tổng chênh lệch CRPS")
    bottom.set_xlabel("Quý đích")
    bottom.xaxis.set_major_locator(YearLocator(3))
    bottom.xaxis.set_major_formatter(DateFormatter("%Y"))
    for axis in (top, bottom):
        styled_axis(axis)
        axis.axvspan(pd.Timestamp("2020-04-01"), pd.Timestamp("2020-07-01"),
                     color="#d5dde5", alpha=0.65, zorder=0)
    fig.savefig(results / "gdp_forecast.pdf")
    plt.close(fig)


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def math_number(value, digits=4):
    return number(value, digits).replace(",", "{,}")


def table_lines(synthetic, gdp, ci):
    # Each fragment is included in the corresponding tabular environment.
    rows = []
    for name in MODELS:
        values = [
            synthetic.loc[(scenario, horizon, name), "crps"]
            for scenario in ("stable", "shift", "variance") for horizon in (1, 4)
        ]
        rows.append(" & ".join([LABELS[name], *map(number, values)]) + r" \\")
    synth_rows = "\n".join(rows) + "\n"

    rows = []
    for name in MODELS[:-1]:
        values = [gdp.loc[(1, name), "crps"], gdp.loc[(4, name), "crps"], gdp.loc[(4, name), "mae"]]
        coverage = number(100 * gdp.loc[(4, name), "coverage90"], 1) + r"\%"
        rows.append(" & ".join([LABELS[name], *map(number, values), coverage]) + r" \\")
    gdp_rows = "\n".join(rows) + "\n"

    comparison = [("shift", "fixed"), ("shift", "cumulative"), ("shift", "window"),
                  ("stable", "fixed"), ("variance", "fixed")]
    scenarios = {"shift": "Điểm gãy trong $P$", "stable": "$P$ ổn định", "variance": "Sốc phương sai"}
    rows = []
    for scene, reference in comparison:
        delta = ci.loc[(scene, 4, "discount", reference)]
        interval = f"[{number(delta.ci_lower)}; {number(delta.ci_upper)}]"
        rows.append(" & ".join([scenarios[scene], LABELS[reference], number(delta.mean_delta),
                                interval]) + r" \\")
    return synth_rows, gdp_rows, "\n".join(rows) + "\n"


def replication_rows():
    def aggregate(path, key, seeds, digits):
        records = [json.loads((path / f"seed-{seed}" / "run.json").read_text()) for seed in range(seeds)]
        for seed, record in enumerate(records):
            if record["seed"] != seed or record["implementation"] != "independent":
                raise ValueError(f"Unexpected run metadata for {path} seed {seed}")
        scores = [record["metrics"][key] for record in records]
        return math_number(mean(scores), digits) + r"\pm " + math_number(stdev(scores), digits)

    return {
        "PaperDSARF": aggregate(results_directory("dsarf") / "regimes-1", "NRMSE", 3, 2),
        "PaperDSARFThree": aggregate(results_directory("dsarf") / "regimes-3", "NRMSE", 3, 2),
        "PaperDSThreeMRMSE": aggregate(results_directory("ds3m"), "1 RMSE", 5, 2),
        "PaperDSThreeMFOne": aggregate(results_directory("ds3m"), "5 F1 score", 5, 3),
        "PaperREDSDS": aggregate(results_directory("redsds"), "mean_weighted_quantile_loss", 3, 5),
        "PaperNCDSSM": aggregate(results_directory("ncdssm"), "forecast_mse", 5, 5),
        "PaperNCDSSMMean": aggregate(results_directory("ncdssm"), "mean_forecast_mse", 5, 5),
        "PaperNCDSSMImputation": aggregate(results_directory("ncdssm"), "imputation_mse", 5, 5),
    }


def write_tables(results):
    synthetic = pd.read_csv(results / "synthetic_summary.csv").set_index(["scenario", "horizon", "model"])
    gdp = pd.read_csv(results / "gdp_summary.csv").set_index(["horizon", "model"])
    ci = pd.read_csv(results / "synthetic_ci.csv").set_index(["scenario", "horizon", "model", "reference"])
    gdp_ci = pd.read_csv(results / "gdp_ci.csv").set_index(["horizon", "model", "reference"])
    protocol = json.loads((results / "protocol.json").read_text())
    scores = pd.read_csv(results / "synthetic_scores.csv.gz")
    stress = scores.loc[(scores.scenario == "variance") & (scores.horizon == 4)
                        & scores.offset.between(0, protocol["synthetic"]["post_break_origins"] - 1)]
    transition_error = stress.groupby("model").transition_error.mean()
    fragments = table_lines(synthetic, gdp, ci)
    tables = (("synthetic_rows.tex", "SyntheticRows"), ("gdp_rows.tex", "GDPRows"),
              ("ci_rows.tex", "ConfidenceRows"))
    for (name, command), fragment in zip(tables, fragments):
        (results / name).write_text(rf"\newcommand{{\{command}}}{{%" + "\n" + fragment + "}\n")

    def updates(section):
        return {row["name"]: row for row in protocol[section]["updates"]}

    syn, real = updates("synthetic"), updates("gdp")
    real_delta = gdp_ci.loc[(4, "discount", "fixed")]
    fitted = protocol["gdp"]["msar"]
    macros = {
        **replication_rows(),
        "ShiftFixed": number(synthetic.loc[("shift", 4, "fixed"), "crps"]),
        "ShiftDiscount": number(synthetic.loc[("shift", 4, "discount"), "crps"]),
        "ShiftWindow": number(synthetic.loc[("shift", 4, "window"), "crps"]),
        "ShiftAR": number(synthetic.loc[("shift", 4, "ar"), "crps"]),
        "ShiftOracle": number(synthetic.loc[("shift", 4, "oracle"), "crps"]),
        "ShiftImprovement": number(-100 * ci.loc[("shift", 4, "discount", "fixed"), "relative_delta"], 2),
        "StableRelative": number(100 * ci.loc[("stable", 4, "discount", "fixed"), "relative_delta"], 2),
        "VarianceFixedError": number(transition_error["fixed"], 3),
        "VarianceDiscountError": number(transition_error["discount"], 3),
        "GDPFixed": number(gdp.loc[(4, "fixed"), "crps"]),
        "GDPDiscount": number(gdp.loc[(4, "discount"), "crps"]),
        "GDPDelta": number(real_delta.mean_delta, 5),
        "GDPLower": number(real_delta.ci_lower, 5),
        "GDPUpper": number(real_delta.ci_upper, 5),
        "GDPRel": number(100 * real_delta.relative_delta, 2),
        "SynthDecay": math_number(syn["discount"]["decay"], 2),
        "SynthPrior": str(syn["discount"]["prior_strength"]),
        "SynthWindow": str(syn["window"]["window"]),
        "SynthWindowPrior": str(syn["window"]["prior_strength"]),
        "GDPDecay": math_number(real["discount"]["decay"], 2),
        "GDPPrior": str(real["discount"]["prior_strength"]),
        "GDPWindow": str(real["window"]["window"]),
        "GDPWindowPrior": str(real["window"]["prior_strength"]),
        "GDPStayLow": math_number(fitted["transition"][0][0], 4),
        "GDPStayHigh": math_number(fitted["transition"][1][1], 4),
        "GDPLowMean": math_number(fitted["intercept"][0], 3),
        "GDPHighMean": math_number(fitted["intercept"][1], 3),
        "GDPPhi": math_number(fitted["phi"], 3),
        "GDPSigma": math_number(fitted["sigma"], 3),
        "GDPTestOne": str(int(gdp.loc[(1, "fixed"), "observations"])),
        "GDPTestFour": str(int(gdp.loc[(4, "fixed"), "observations"])),
    }
    lines = [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items()]
    (results / "result_values.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    results = results_directory("asnm")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    write_tables(results)
    synthetic_figure(results)
    gdp_figure(results)
