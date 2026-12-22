"""Plot COMETKiwi score distributions for News Commentary en-zh and en-fr.

Usage:
    python plot_translation.py
    python plot_translation.py --palette slate_sage
    python plot_translation.py --palette sand_indigo

Outputs:
    translation_score_dist.pdf
    translation_score_dist.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter, MaxNLocator


HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
SRC = HERE.parent / "build_task" / "multilingual"

CFG = {
    "zh": {"thr": 0.1, "min_score": 0.7},
    "fr": {"thr": 0.1, "min_score": 0.5},
}

PALETTES = {
    "slate_sage": {
        "original": "#94A3B8",
        "original_alpha": 0.55,
        "hy": "#3B8276",
        "hy_alpha": 0.65,
        "below_threshold": "#D8DEE6",
    },
    "sand_indigo": {
        "original": "#C7C2BA",
        "original_alpha": 0.60,
        "hy": "#4B6E94",
        "hy_alpha": 0.70,
        "below_threshold": "#DCDCDC",
    },
}


def load(code):
    original_scores = []
    hy_scores = []
    path = SRC / f"news_commentary_en_{code}_comet.jsonl"

    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            original_scores.append(row["target_score"])
            hy_scores.append(row["hy_score"])

    return np.asarray(original_scores), np.asarray(hy_scores)


def display_limits(series, thresholds, bin_width):
    """Include the central 99% of each distribution and all thresholds."""
    bounds = np.array([np.quantile(values, [0.005, 0.995]) for values in series])
    low = min(bounds[:, 0].min(), min(thresholds))
    high = max(bounds[:, 1].max(), max(thresholds))

    left = (np.floor(low / bin_width) - 1) * bin_width
    right = (np.ceil(high / bin_width) + 1) * bin_width
    return left, right


def format_count(value, _):
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def main(palette="slate_sage"):
    if palette not in PALETTES:
        raise ValueError(
            f"Unknown palette {palette!r}. Choose from {', '.join(PALETTES)}."
        )

    colors = PALETTES[palette]
    ink_color = "#333333"
    datasets = {code: load(code) for code in CFG}
    gains = {
        code: hy - original
        for code, (original, hy) in datasets.items()
    }

    score_bins = np.linspace(0, 1, 81)
    gain_bins = np.round(np.linspace(-1, 1, 101), 10)

    # Both language directions share the same horizontal scale within each column.
    score_limits = display_limits(
        [scores for pair in datasets.values() for scores in pair],
        [config["min_score"] for config in CFG.values()],
        score_bins[1] - score_bins[0],
    )
    gain_limits = display_limits(
        list(gains.values()),
        [0, *(config["thr"] for config in CFG.values())],
        gain_bins[1] - gain_bins[0],
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
    fig.subplots_adjust(
        left=0.075, right=0.985, bottom=0.11, top=0.975,
        wspace=0.16, hspace=0.12,
    )

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#888888")
            ax.spines[side].set_linewidth(0.8)

        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=":", linewidth=0.8, color="#DADADA")
        ax.yaxis.set_major_formatter(FuncFormatter(format_count))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(
            labelsize=11, length=3, color="#888888", labelcolor=ink_color
        )

    for row, (code, (original, hy)) in enumerate(datasets.items()):
        ax_score, ax_gain = axes[row]
        min_score = CFG[code]["min_score"]
        threshold = CFG[code]["thr"]
        gain = gains[code]

        # Left column: original and HY translation scores.
        hist_style = {
            "bins": score_bins,
            "edgecolor": "white",
            "linewidth": 0.3,
        }
        _, _, original_bars = ax_score.hist(
            original,
            color=colors["original"],
            alpha=colors["original_alpha"],
            **hist_style,
        )
        _, _, hy_bars = ax_score.hist(
            hy,
            color=colors["hy"],
            alpha=colors["hy_alpha"],
            **hist_style,
        )
        cutoff_line = ax_score.axvline(
            min_score, color=ink_color, linestyle="--", linewidth=1.1
        )

        ax_score.set_xlim(*score_limits)
        ax_score.set_ylabel("Sentence pairs", fontsize=12)
        ax_score.text(
            0.025, 0.965, rf"en $\rightarrow$ {code}",
            transform=ax_score.transAxes,
            ha="left", va="top",
            fontsize=14, fontweight="bold", color=ink_color,
        )
        ax_score.legend(
            [original_bars[0], hy_bars[0], cutoff_line],
            ["Original", "HY-MT1.5-7B", f"Min. score: {min_score:g}"],
            loc="upper left",
            bbox_to_anchor=(0.025, 0.85),
            prop={"size": 15, "weight": "bold"},
            frameon=False,
            borderaxespad=0,
            borderpad=0,
            handlelength=1.0,
            handletextpad=0.45,
            labelspacing=0.32,
        )

        # Right column: align a bin edge with the replacement threshold.
        edges = np.unique(np.append(gain_bins, threshold))
        counts, _ = np.histogram(gain, bins=edges)
        highlighted = edges[:-1] >= threshold

        bar_colors = np.where(
            highlighted[:, None],
            to_rgba(colors["hy"], alpha=0.9),
            to_rgba(colors["below_threshold"]),
        )
        ax_gain.bar(
            edges[:-1], counts,
            width=np.diff(edges), align="edge",
            color=bar_colors, edgecolor="white", linewidth=0.3,
        )
        ax_gain.axvline(
            threshold, color=ink_color, linestyle="--", linewidth=1.1
        )
        ax_gain.set_xlim(*gain_limits)
        ax_gain.margins(y=0.12)

        # Compute the replacement rate over all pairs before cropping the view.
        replaced_share = np.mean(gain >= threshold)
        peak_height = counts[highlighted].max(initial=0)
        y_top = ax_gain.get_ylim()[1]
        label_x = threshold + 0.035 * (gain_limits[1] - gain_limits[0])
        label_y = min(peak_height + 0.045 * y_top, 0.93 * y_top)

        ax_gain.text(
            label_x, label_y, f"Replaced: {replaced_share:.1%}",
            ha="left", va="bottom",
            fontsize=12, fontweight="bold", color=colors["hy"],
        )

    axes[1, 0].set_xlabel("(a) COMETKiwi score", fontsize=13, labelpad=8)
    axes[1, 1].set_xlabel(
        r"(b) COMETKiwi score gain (HY $-$ original)",
        fontsize=13, labelpad=8,
    )

    # Typography for the final half-page figure.
    for ax in axes.flat:
        # Tick labels
        ax.tick_params(axis="both", labelsize=16, width=1.0, length=4)
        for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
            tick_label.set_fontweight("bold")
            tick_label.set_color("#333333")

        # Axis titles
        for axis_label in (ax.xaxis.label, ax.yaxis.label):
            axis_label.set_fontsize(18)
            axis_label.set_fontweight("bold")
            axis_label.set_color("#262626")

    for ax_score, ax_gain in axes:
        # Language labels: en → zh / en → fr
        for label in ax_score.texts:
            label.set_fontsize(20)
            label.set_fontweight("bold")

        # Left-column legends
        for label in ax_score.get_legend().get_texts():
            label.set_fontweight("bold")
            label.set_color("#333333")

        # Right-column replacement percentages
        for label in ax_gain.texts:
            label.set_fontsize(18)
            label.set_fontweight("bold")

    # Leave room for the larger tick labels and bottom axis titles.
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.14, top=0.975,
        wspace=0.22, hspace=0.15,
    )

    fig.savefig(
        FIGURES / "translation_score_dist.pdf",
        dpi=300, bbox_inches="tight", pad_inches=0.05,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--palette", choices=PALETTES, default="slate_sage")
    args = parser.parse_args()
    main(palette=args.palette)