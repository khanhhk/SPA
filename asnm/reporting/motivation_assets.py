"""Generate Figure 1.1 illustrating switching-rate break vs. variance shock on MS-AR."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..simulation import BREAK, LENGTH, P0, P1, POST
from .style import COLORS, configure_matplotlib, results_directory, styled_axis


def _simulate_with_states(seed: int):
    rng = np.random.default_rng(seed)
    burn = 200
    innovations = rng.standard_normal(LENGTH + burn)
    uniforms = rng.random(LENGTH + burn)
    out = {}
    for scenario in ("shift", "variance"):
        path = np.broadcast_to(P0, (LENGTH + burn, 2, 2)).copy()
        noise = np.full(LENGTH + burn, 0.75)
        if scenario == "shift":
            path[BREAK + burn :] = P1
        else:
            noise[BREAK + burn : BREAK + burn + POST] *= 2
        states = np.zeros(LENGTH + burn, dtype=int)
        states[0] = int(uniforms[0] < 0.5)
        y = np.zeros(LENGTH + burn)
        for t in range(1, len(y)):
            states[t] = int(uniforms[t] >= path[t, states[t - 1], 0])
            y[t] = (-1 if states[t] == 0 else 1) + 0.4 * y[t - 1] + noise[t] * innovations[t]
        out[scenario] = (y[burn:], states[burn:])
    return out


def build(results: Path | None = None) -> None:
    results = results or results_directory("asnm")
    configure_matplotlib()
    # Choose a deterministic seed that visually exhibits clean persistent regimes pre-break
    # and clear contrast between rapid switching (shift) and amplified spread (variance).
    data = _simulate_with_states(seed=2014)
    offsets = np.arange(-40, 50)
    idx = BREAK + offsets

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.35), sharey=True, layout="constrained")
    panels = [
        ("shift", "Điểm gãy tốc độ chuyển ($P_{ii}: 0{,}95 \\rightarrow 0{,}75$)", COLORS["discount"]),
        ("variance", "Sốc phương sai ($2\\sigma$ trong 40 bước, $P_{ii}=0{,}95$)", COLORS["window"]),
    ]

    for axis, (scenario, title, accent) in zip(axes, panels):
        y, states = data[scenario]
        yw, sw = y[idx], states[idx]
        # Shade regime S_t = 2 (high mean) softly in background so dwell times are visually obvious
        in_high = sw == 1
        start = None
        for k, flag in enumerate(in_high):
            if flag and start is None:
                start = offsets[k]
            elif not flag and start is not None:
                axis.axvspan(start - 0.5, offsets[k] - 0.5, color="#dbeafe", alpha=0.55, zorder=0)
                start = None
        if start is not None:
            axis.axvspan(start - 0.5, offsets[-1] + 0.5, color="#dbeafe", alpha=0.55, zorder=0)

        # Highlight intervention window on top border
        if scenario == "shift":
            axis.axvspan(0, offsets[-1], ymin=0.93, ymax=1.0, color=accent, alpha=0.35, zorder=1)
        else:
            axis.axvspan(0, POST - 1, ymin=0.93, ymax=1.0, color=accent, alpha=0.40, zorder=1)

        axis.axvline(0, color=accent, linewidth=1.35, linestyle="--", zorder=2)
        if scenario == "variance":
            axis.axvline(POST - 1, color=accent, linewidth=1.0, linestyle=":", alpha=0.8, zorder=2)
        axis.plot(offsets, yw, color="#0f172a", linewidth=1.35, zorder=3)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=9.8)
        axis.set_xlabel("Số bước tính từ mốc can thiệp ($t = 400$)")
        axis.set_xlim(offsets[0], offsets[-1])
        styled_axis(axis)

    axes[0].set_ylabel("Quan sát $Y_t$")
    # Compact legend explaining regime shading
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#0f172a", lw=1.4, label="Chuỗi quan sát $Y_t$"),
        Patch(facecolor="#dbeafe", edgecolor="#93c5fd", alpha=0.7, label="Giai đoạn ở chế độ cao ($S_t = 2$)"),
        Line2D([0], [0], color="#64748b", lw=1.2, ls="--", label="Mốc bắt đầu biến động ($t = 400$)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(results / "motivation_shifts.pdf")
    plt.close(fig)


if __name__ == "__main__":
    build()
