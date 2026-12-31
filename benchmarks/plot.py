"""Plots the running times on the comparator and Grover benchmarks."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from benchmarks.runner import OURS
from benchmarks.suite import RESULTS
from benchmarks.tables import load_results

INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {
    "ours": "#257de0",
    "statevector": "#f47230",
    "matrix_product_state": "#00b894",
}
LABELS = {
    "ours": "Ours",
    "statevector": "State vector (Qiskit Aer)",
    "matrix_product_state": "MPS (Qiskit Aer)",
}


def _format_tick(seconds: float, _) -> str:
    return f"{seconds:g} s" if seconds >= 1 else f"{seconds * 1000:g} ms"


# 'ours' is the name of the method to show as ours
def _plot_panel(axis, benchmark: str, x: str, ours: str, title: str, x_label: str):
    results = load_results(benchmark)
    for method, color in COLORS.items():
        key = ours if method == "ours" else method
        points = [
            (r[x], r["times_s"][key])
            for r in results
            if not isinstance(r["times_s"][key], str)
        ]
        axis.plot(
            *zip(*points),
            color=color,
            label=LABELS[method],
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
        )

    limit = results[0]["timeout_s"]
    axis.axhline(limit, color=SECONDARY_INK, linewidth=1, linestyle=(0, (4, 3)))
    axis.annotate(
        "time limit",
        (1, limit),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        color=SECONDARY_INK,
        fontsize=9,
    )

    axis.set_yscale("log")
    axis.set_ylim(4e-5, 500)
    axis.yaxis.set_major_formatter(FuncFormatter(_format_tick))
    axis.yaxis.minorticks_off()
    axis.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    axis.set_xlabel(x_label, color=SECONDARY_INK)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SECONDARY_INK, length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(AXIS)


def make_plot():
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    _plot_panel(
        axes[0],
        "comparator",
        "size",
        "ours_direct",
        "Comparing two numbers",
        "bits per number",
    )
    axes[0].set_xticks([1, 5, 10, 15, 19])
    _plot_panel(
        axes[1],
        "grover",
        "qubits",
        OURS,
        "Grover search, 5 iterations",
        "qubits (log scale)",
    )
    axes[1].set_xscale("log")
    axes[1].set_xticks([5, 10, 25, 50, 100, 200, 500, 1000])
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda qubits, _: f"{qubits:,.0f}"))
    axes[1].xaxis.minorticks_off()
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.06, 1.02),
        ncols=3,
        frameon=False,
        labelcolor=SECONDARY_INK,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    path = RESULTS / "plot.png"
    figure.savefig(path, dpi=160)
    print("saved", path)
