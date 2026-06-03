#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import FixedFormatter, FixedLocator

BASE_DIR = Path(__file__).resolve().parent

# Keep the academic tick labels, but compress the wide x-intervals a bit.
X_TICKS = np.array([0.1, 1.0, 2.0, 5.0, 10.0], dtype=float)
X_TICK_POS = np.array([0.10, 0.3, 0.8, 1.5, 2.5], dtype=float)

# ==========================================
# 终极美观调整：压缩 Inset 高度 + 2.4 起点
# ==========================================
# Layout controls.
FIG_WIDTH = 4.2
FIG_HEIGHT = 3.5  
# 【修改点】降低 Inset 的相对高度 (从 0.55 缩小到 0.48)，并稍微抬高它的起始位置 (0.36)
INSET_BOUNDS = [0.14, 0.36, 0.45, 0.48] 

# Main y-axis controls for the outer plot only.
# 【修改点】将起点 2.3 修改为 2.4
MAIN_Y_VALUES = np.array([ 2.4, 2.5, 3.0, 5.5], dtype=float)
# 重新计算非线性映射，以完美贴合缩短后的 Inset 上下边缘
MAIN_Y_POS = np.array([0.00, 0.02, 0.06, 0.18], dtype=float) 
MAIN_Y_TICKS = np.array([2.4, 2.5, 3.0, 5.5], dtype=float)
MAIN_Y_MARGIN = 0.015 

# Inset y-axis controls.
INSET_Y_LIM = (2.388, 2.455)
INSET_Y_TICKS = np.array([2.40, 2.45], dtype=float)
# ==========================================

# Label spacing controls.
MAIN_X_LABELPAD = 7.0
MAIN_Y_LABELPAD = 2.5
INSET_X_LABELPAD = 1.0
INSET_Y_LABELPAD = 1.0


def to_compact_x(values: np.ndarray) -> np.ndarray:
    return np.interp(values, X_TICKS, X_TICK_POS)


def to_compact_main_y(values: np.ndarray) -> np.ndarray:
    return np.interp(values, MAIN_Y_VALUES, MAIN_Y_POS)


def discover_metric_files(base_dir: Path) -> list[Path]:
    files = [p for p in sorted(base_dir.glob("*.txt")) if p.name != "convergence_metrics.txt"]
    return files


def metric_key(path: Path) -> int:
    stem = path.stem.lower()
    order = {"llll": 0, "hlll": 1, "hhll": 2, "hhhl": 3, "hhhh": 4}
    for key, idx in order.items():
        if key in stem:
            return idx
    return 99


def load_metrics(path: Path):
    sample_counts = []
    med = []
    mred = []
    nmed = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("SampleCount") or line.startswith("Final"):
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            sample_counts.append(int(parts[0]))
            med.append(float(parts[1]))
            mred.append(float(parts[2]))
            nmed.append(float(parts[3]))

    return np.array(sample_counts), np.array(med), np.array(mred), np.array(nmed)


def pretty_label(path: Path) -> str:
    stem = path.stem.lower()
    if "llll" in stem:
        return "APSEM-LLLL"
    if "hlll" in stem:
        return "APSEM-HLLL"
    if "hhll" in stem:
        return "APSEM-HHLL"
    if "hhhl" in stem:
        return "APSEM-HHHL"
    if "hhhh" in stem:
        return "APSEM-HHHH"
    return path.stem


def plot_one_metric(ax, x, y, label, style_idx):
    styles = [
        {"color": "black", "marker": "o", "linestyle": "-"},
        {"color": "#005b96", "marker": "s", "linestyle": "-"},
        {"color": "#d62728", "marker": "^", "linestyle": "-"},
        {"color": "#2ca02c", "marker": "D", "linestyle": "-"},
        {"color": "#9467bd", "marker": "v", "linestyle": "-"},
    ]
    style = styles[style_idx % len(styles)]
    ax.plot(
        x,
        y,
        marker=style["marker"],
        linestyle=style["linestyle"],
        color=style["color"],
        markerfacecolor="none",
        markeredgewidth=1.1,
        label=label,
    )


def set_compact_x_ticks(axis) -> None:
    axis.xaxis.set_major_locator(FixedLocator(X_TICK_POS))
    axis.xaxis.set_major_formatter(FixedFormatter(["0.1", "1", "2", "5", "10"]))


def set_compact_main_y_ticks(axis) -> None:
    axis.yaxis.set_major_locator(FixedLocator(to_compact_main_y(MAIN_Y_TICKS)))
    axis.yaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in MAIN_Y_TICKS]))


def main() -> None:
    metric_files = sorted(discover_metric_files(BASE_DIR), key=metric_key)
    if not metric_files:
        raise FileNotFoundError(f"No metric txt files found in {BASE_DIR}")

    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.linewidth": 1.35,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.8,
        "mathtext.fontset": "stix",
    })

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=300)
    axins = ax.inset_axes(INSET_BOUNDS)

    min_x_val = float("inf")
    max_x_val = float("-inf")
    min_y_val = float("inf")
    max_y_val = float("-inf")
    zoom_x_min = float("inf")
    zoom_x_max = float("-inf")

    for idx, path in enumerate(metric_files):
        sample_counts, med, mred, nmed = load_metrics(path)
        x_raw = sample_counts / 1e6
        x = to_compact_x(x_raw)
        mred_pct = mred * 100
        mred_pct_main = to_compact_main_y(mred_pct)

        max_x_val = max(max_x_val, x.max())
        min_x_val = min(min_x_val, x.min())
        max_y_val = max(max_y_val, mred_pct_main.max())
        min_y_val = min(min_y_val, mred_pct_main.min())

        if "llll" not in path.stem.lower():
            zoom_x_min = min(zoom_x_min, x.min())
            zoom_x_max = max(zoom_x_max, x.max())

        label = pretty_label(path)
        plot_one_metric(ax, x, mred_pct_main, label, idx)
        plot_one_metric(axins, x, mred_pct, f"_{label}", idx)

    ax.set_xlim(X_TICK_POS[0] - 0.12, X_TICK_POS[-1] + 0.12)
    axins.set_xlim(X_TICK_POS[0] - 0.16, X_TICK_POS[-1] + 0.12)

    ax.set_ylim(MAIN_Y_POS[0] - MAIN_Y_MARGIN, MAIN_Y_POS[-1] + MAIN_Y_MARGIN)
    axins.set_ylim(*INSET_Y_LIM)

    set_compact_x_ticks(ax)
    set_compact_x_ticks(axins)
    set_compact_main_y_ticks(ax)
    axins.set_yticks(INSET_Y_TICKS)

    axins.spines["top"].set_visible(False)
    axins.spines["right"].set_visible(False)
    axins.spines["left"].set_linewidth(1.2)
    axins.spines["bottom"].set_linewidth(1.2)
    axins.set_xlabel("Sample Size ($10^6$)", fontsize=10.5, fontweight="bold", labelpad=INSET_X_LABELPAD)
    axins.set_ylabel("MRED (%)", fontsize=10.5, fontweight="bold", labelpad=INSET_Y_LABELPAD)
    axins.tick_params(axis="both", which="major", labelsize=9.5, width=1.0, length=3.0, pad=1.1)
    axins.grid(True, which="major", linestyle="--", linewidth=0.45, color="gray", alpha=0.45)

    custom_dash = (0, (6, 6))
    con1 = ConnectionPatch(
        xyA=(0, 0),
        coordsA=axins.transAxes,
        xyB=(zoom_x_min, to_compact_main_y(np.array([INSET_Y_LIM[1]], dtype=float))[0]),
        coordsB=ax.transData,
        color="black",
        linestyle=custom_dash,
        linewidth=1.3,
        shrinkA=11,
        shrinkB=12,
    )
    con2 = ConnectionPatch(
        xyA=(1, 0),
        coordsA=axins.transAxes,
        xyB=(zoom_x_max, to_compact_main_y(np.array([INSET_Y_LIM[1]], dtype=float))[0]),
        coordsB=ax.transData,
        color="black",
        linestyle=custom_dash,
        linewidth=1.3,
        shrinkA=11,
        shrinkB=12,
    )
    ax.add_patch(con1)
    ax.add_patch(con2)

    ax.set_xlabel("Sample Size ($10^6$)", fontsize=14, fontweight="bold", labelpad=MAIN_X_LABELPAD)
    ax.set_ylabel("MRED (%)", fontsize=14, fontweight="bold", labelpad=MAIN_Y_LABELPAD)
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.2, length=4.0, pad=1.7)
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, color="gray", alpha=0.45)

    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.985, 0.6),
        frameon=True,
        edgecolor="black",
        fancybox=False,
        shadow=False,
        fontsize=9.3,
        borderpad=0.35,
        handlelength=2.0,
        labelspacing=0.35,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.45)
    ax.spines["bottom"].set_linewidth(1.45)

    plt.tight_layout(pad=0.2)
    output_pdf = BASE_DIR / "mred_convergence.pdf"
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight", pad_inches=0.01)
    print(f"Saved figure to {output_pdf}")
    plt.close(fig)


if __name__ == "__main__":
    main()