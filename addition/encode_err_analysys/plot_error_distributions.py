#!/usr/bin/env python3
"""Plot uniform and Gaussian error-distance CDF curves in one compact figure."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcdefaults()
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 13,
    'axes.linewidth': 0.8,
    'lines.linewidth': 2.0,
    'lines.markersize': 6.5,
    'mathtext.fontset': 'stix'
})

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "output_dist"

UNIFORM_FILES = {
    r"5-bit Encoding HP_Compressor ($\mathbf{T1}$)": OUT_DIR / "hp_u5.txt",
    r"6-bit Encoding HP_Compressor ($\mathbf{T1}$)": OUT_DIR / "hp_u6.txt",
    r"5-bit Encoding LP_Compressor ($\mathbf{T1'}$)": OUT_DIR / "lp_u5.txt",
    r"6-bit Encoding LP_Compressor ($\mathbf{T1'}$)": OUT_DIR / "lp_u6.txt",
}

GAUSSIAN_FILES = {
    r"5-bit Encoding HP_Compressor ($\mathbf{T1}$)": OUT_DIR / "hp_g5.txt",
    r"6-bit Encoding HP_Compressor ($\mathbf{T1}$)": OUT_DIR / "hp_g6.txt",
    r"5-bit Encoding LP_Compressor ($\mathbf{T1'}$)": OUT_DIR / "lp_g5.txt",
    r"6-bit Encoding LP_Compressor ($\mathbf{T1'}$)": OUT_DIR / "lp_g6.txt",
}

ED_RE = re.compile(r"ED=([0-9]+)\s+count=([0-9]+)")


def load_hist(path: Path) -> dict[int, int]:
    hist: dict[int, int] = {}
    if not path.exists():
        print(f"Warning: File not found {path}")
        return hist
        
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            m = ED_RE.search(line)
            if m:
                hist[int(m.group(1))] = int(m.group(2))
    return hist


def hist_to_pmf(hist: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if not hist:
        return np.array([0]), np.array([1.0])
    max_ed = max(hist)
    x = np.arange(max_ed + 1)
    counts = np.array([hist.get(i, 0) for i in x], dtype=float)
    total = counts.sum() if counts.sum() > 0 else 1.0
    return x, counts / total


BASE_STYLE_MAP = {
    r"5-bit Encoding HP_Compressor ($\mathbf{T1}$)": {'color': 'black',   'marker': 'o'},
    r"6-bit Encoding HP_Compressor ($\mathbf{T1}$)": {'color': '#d62728', 'marker': '^'},
    r"5-bit Encoding LP_Compressor ($\mathbf{T1'}$)": {'color': '#005b96', 'marker': 's'},
    r"6-bit Encoding LP_Compressor ($\mathbf{T1'}$)": {'color': '#2ca02c', 'marker': 'D'},
}

DISTRIBUTION_STYLE_MAP = {
    "Uniform": {'linestyle': '-', 'markerfacecolor': 'none', 'suffix': 'U'},
    "Gaussian": {'linestyle': (0, (4, 2)), 'markerfacecolor': None, 'suffix': 'G'},
}

DISPLAY_LABEL_MAP = {
    r"5-bit Encoding HP_Compressor ($\mathbf{T1}$)": r"5-bit Encoding HP_Compressor ($\mathbf{T1}$)",
    r"6-bit Encoding HP_Compressor ($\mathbf{T1}$)": r"6-bit Encoding HP_Compressor ($\mathbf{T1}$)",
    r"5-bit Encoding LP_Compressor ($\mathbf{T1'}$)": r"5-bit Encoding LP_Compressor ($\mathbf{T1'}$)",
    r"6-bit Encoding LP_Compressor ($\mathbf{T1'}$)": r"6-bit Encoding LP_Compressor ($\mathbf{T1'}$)",
}


DEFAULT_LAYOUT = {
    "figsize": (4, 3),
    "xlim": (0.0, 3.5),
    "xtick_step": 1.0,
    "xticks": None,
    "zero_tick_offset": 0.088,
    "ylim": (35, 105),
    "ytick_step": 10.0,
    "yticks": [40, 50, 60, 70, 80, 90, 100],
    "xlabel_pad": 2,
    "ylabel_pad": 2,
    "tick_pad": 1.5,
    "legend_loc": "lower right",
    "legend_bbox": (0.999, 0.005),
    "legend_fontsize": 7.8,
    "tight_layout_pad": 0.16,
    "save_pad_inches": 0.01,
}


def parse_float_pair(raw: str, option_name: str) -> tuple[float, float]:
    values = [item.strip() for item in raw.split(",")]
    if len(values) != 2:
        raise ValueError(f"{option_name} expects two comma-separated values, got: {raw}")
    return float(values[0]), float(values[1])


def parse_float_list(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def generate_ticks(limits: tuple[float, float], step: float | None) -> list[float] | None:
    if step is None or step <= 0:
        return None
    lower, upper = limits
    return list(np.arange(lower, upper + step * 0.5, step))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot CDF curves and expose compact-layout knobs for manual tuning."
    )
    parser.add_argument("--figsize", help="Figure size as width,height. Example: 5.0,3.6")
    parser.add_argument("--xlim", help="X-axis range as min,max. Example: 0,4")
    parser.add_argument("--xticks", help="Comma-separated x ticks. Example: 0,0.8,1.6,2.4,3.2,4")
    parser.add_argument("--ylim", help="Y-axis range as min,max. Example: 45,100")
    parser.add_argument("--yticks", help="Comma-separated y ticks. Example: 45,55,65,75,85,95")
    parser.add_argument("--ytick-step", type=float, help="Auto-generate y ticks using the current ylim.")
    parser.add_argument("--legend-anchor", help="Legend bbox anchor as x,y. Smaller x moves the box left.")
    parser.add_argument("--tight-pad", type=float, help="Padding passed to tight_layout.")
    parser.add_argument("--save-pad", type=float, help="Padding passed to savefig pad_inches.")
    return parser.parse_args()


def build_layout_config(args: argparse.Namespace) -> dict[str, object]:
    layout = DEFAULT_LAYOUT.copy()

    if args.figsize:
        layout["figsize"] = parse_float_pair(args.figsize, "--figsize")
    if args.xlim:
        layout["xlim"] = parse_float_pair(args.xlim, "--xlim")
    if args.xticks:
        layout["xticks"] = parse_float_list(args.xticks)
    elif layout["xticks"] is None and layout["xtick_step"] is not None:
        layout["xticks"] = generate_ticks(layout["xlim"], layout["xtick_step"])
    if args.ylim:
        layout["ylim"] = parse_float_pair(args.ylim, "--ylim")
    if args.yticks:
        layout["yticks"] = parse_float_list(args.yticks)
    elif args.ytick_step:
        layout["yticks"] = generate_ticks(layout["ylim"], args.ytick_step)
    elif layout["yticks"] is None and layout["ytick_step"] is not None:
        layout["yticks"] = generate_ticks(layout["ylim"], layout["ytick_step"])
    if args.legend_anchor:
        layout["legend_bbox"] = parse_float_pair(args.legend_anchor, "--legend-anchor")
    if args.tight_pad is not None:
        layout["tight_layout_pad"] = args.tight_pad
    if args.save_pad is not None:
        layout["save_pad_inches"] = args.save_pad

    return layout


def plot_cdf(
    data_map: dict[tuple[str, str], dict[int, int]],
    output_filename: str,
    layout: dict[str, object],
) -> None:
    if not any(data_map.values()):
        print(f"Skipping {output_filename} due to empty data.")
        return

    fig, ax = plt.subplots(figsize=layout["figsize"], dpi=300)

    for (label, distribution), hist in data_map.items():
        if not hist:
            continue

        x, pmf = hist_to_pmf(hist)
        x_plot = x.astype(float)
        x_plot[x_plot == 0] += layout["zero_tick_offset"]
        cdf = np.cumsum(pmf) * 100.0

        base_style = BASE_STYLE_MAP[label]
        distribution_style = DISTRIBUTION_STYLE_MAP[distribution]
        ax.plot(
            x_plot,
            cdf,
            color=base_style['color'],
            marker=base_style['marker'],
            linestyle=distribution_style['linestyle'],
            markerfacecolor=distribution_style['markerfacecolor'],
            markeredgewidth=1.4,
            linewidth=2.0,
            label=f"{DISPLAY_LABEL_MAP[label]} ({distribution})",
        )

    ax.set_xlabel('Error Distance', fontsize=14, fontweight='bold', labelpad=layout["xlabel_pad"])
    ax.set_ylabel('Cumulative Probability (%)', fontsize=14, fontweight='bold', labelpad=layout["ylabel_pad"])

    xtick_positions = list(layout["xticks"])
    xtick_labels: list[str] = []
    if xtick_positions and abs(xtick_positions[0]) < 1e-12:
        xtick_positions[0] = layout["zero_tick_offset"]
    for tick in layout["xticks"]:
        xtick_labels.append(f"{int(tick)}" if float(tick).is_integer() else f"{tick:g}")

    ax.set_xlim(*layout["xlim"])
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels)

    ax.set_ylim(*layout["ylim"])
    ax.set_yticks(layout["yticks"])

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=12.5, width=1.5, length=4, pad=layout["tick_pad"])
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, color='gray', alpha=0.5)

    legend = ax.legend(
        loc=layout["legend_loc"],
        bbox_to_anchor=layout["legend_bbox"],
        ncol=1,
        frameon=True,
        edgecolor='black',
        fancybox=False,
        shadow=False,
        fontsize=layout["legend_fontsize"],
        handlelength=2.6,
        handletextpad=0.3,
        borderpad=0.24,
        labelspacing=0.2,
        markerscale=0.62,
    )

    for text, line in zip(legend.get_texts(), legend.get_lines()):
        if "(Gaussian)" in text.get_text():
            line.set_linestyle((0, (2.2, 1.2)))

    plt.tight_layout(pad=layout["tight_layout_pad"])
    plt.savefig(output_filename, format='pdf', bbox_inches='tight', pad_inches=layout["save_pad_inches"])
    print(f"Successfully generated: {output_filename}")
    plt.show()


def main() -> None:
    args = parse_args()
    layout = build_layout_config(args)

    uniform_map = {label: load_hist(path) for label, path in UNIFORM_FILES.items()}
    gaussian_map = {label: load_hist(path) for label, path in GAUSSIAN_FILES.items()}

    combined_map: dict[tuple[str, str], dict[int, int]] = {
        (label, "Uniform"): hist for label, hist in uniform_map.items()
    }
    combined_map.update({
        (label, "Gaussian"): hist for label, hist in gaussian_map.items()
    })

    plot_cdf(combined_map, "CDF_Combined_Distributions.pdf", layout)


if __name__ == "__main__":
    main()
