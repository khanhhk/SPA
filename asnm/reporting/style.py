"""Shared plotting style, LaTeX formatting, and result-directory helpers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    "ar": "AR(1)",
    "fixed": "MS-AR cố định",
    "cumulative": "MS-AR tích lũy",
    "window": "MS-AR cửa sổ",
    "discount": "MS-AR chiết khấu",
    "oracle": "MS-AR biết $P_t$",
}
COLORS = {"fixed": "#334155", "window": "#b45309", "discount": "#057b72", "oracle": "#365db5"}
MODELS = tuple(LABELS)


def configure_matplotlib() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})


def results_directory(component: str) -> Path:
    return REPO_ROOT / component / "results"


def styled_axis(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#a4b4c0")
    axis.grid(axis="y", color="#e3ebf0", linewidth=0.8)
    axis.set_axisbelow(True)


def number(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def math_number(value: float, digits: int = 4) -> str:
    return number(value, digits).replace(",", "{,}")


def rows_command(name: str, rows) -> str:
    formatted = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return rf"\newcommand{{\{name}}}{{%" + "\n" + formatted + "\n}\n"
