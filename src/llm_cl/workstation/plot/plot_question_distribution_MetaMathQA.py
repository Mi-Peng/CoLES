"""How concentrated augmented math datasets are on their source questions (cumulative-share curve).

Each source question is ranked by how many training examples it produced; the curve shows the
cumulative share of examples covered by the top x% of source questions (dashed: every question
contributes equally).

    MetaMathQA      grouped by its `original_question` field (questions are rewritten, so the
                    rewritten `query` cannot be used to group).
    dart-math-hard  has no original-question field; its `query` is the unmodified MATH / GSM8K
                    problem and only `response` is augmented (rejection-sampled), so examples are
                    grouped by `query` (exact string match).

Usage:
    python plot_question_distribution_MetaMathQA.py                     # MetaMathQA
    python plot_question_distribution_MetaMathQA.py --dataset dart-math-hard
    python plot_question_distribution_MetaMathQA.py --dataset combined     # both curves, one figure

Output (under output/figures):
    source_question_concentration.pdf                  (MetaMathQA)
    source_question_concentration_dart-math-hard.pdf   (dart-math-hard)
    source_question_concentration_combined.pdf         (combined)
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from datasets import load_dataset
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# name -> how to load it and which field identifies the source question.
# Revisions are the ones hfpengmi0041/cl-math was built from.
DATASETS = {
    "metamathqa": {
        "path": "meta-math/MetaMathQA",
        "revision": "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18",
        "group_by": "original_question",
        "save_name": "source_question_concentration.pdf",
        "legend_loc": "upper left",
        "note_xy": (0.82, 0.18),
    },
    "dart-math-hard": {
        "path": "hkust-nlp/dart-math-hard",
        "revision": "0c2603fba274c2e83ec9121bee3067e286ced194",
        "group_by": "query",
        "save_name": "source_question_concentration_dart-math-hard.pdf",
        # the curve rises steeply here, so the legend moves off the top-left corner
        "legend_loc": "lower right",
        "note_xy": (0.78, 0.40),
    },
}


def source_question_counts(name):
    """Number of training examples per source question."""
    spec = DATASETS[name]
    ds = load_dataset(spec["path"], split="train", revision=spec["revision"])
    counts = Counter(ds[spec["group_by"]])
    return np.asarray(list(counts.values()), dtype=np.int64)


def plot_cumulative_contribution(counts, save_path, legend_loc="upper left", note_xy=(0.82, 0.18)):
    sorted_counts = np.sort(counts)[::-1]
    n = len(sorted_counts)

    x = np.arange(n + 1) / n
    y = np.concatenate(([0.0], np.cumsum(sorted_counts) / counts.sum()))

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.linewidth": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(
            figsize=(6, 4.5),
            layout="constrained",
        )

        ax.plot(
            x, y,
            color="#648BC1",
            linewidth=3,
            label="Observed distribution",
        )
        ax.plot(
            [0, 1], [0, 1],
            color="#9CA3AF",
            linestyle="--",
            linewidth=2,
            label="Equal examples per source question",
        )

        # point farthest above the diagonal
        k = int(np.argmax(y - x))
        top_x, top_y = x[k], y[k]

        ax.scatter(
            top_x, top_y,
            color="#D16B47",
            s=40,
            zorder=3,
        )
        ax.vlines(
            top_x, 0, top_y,
            color="#D16B47",
            linestyle=":",
            linewidth=2,
        )
        ax.hlines(
            top_y, 0, top_x,
            color="#D16B47",
            linestyle=":",
            linewidth=2,
        )
        ax.annotate(
            f"{top_x:.1%} of original questions\n"
            f"account for {top_y:.1%}\n"
            f"of training examples",
            xy=(top_x, top_y),
            xytext=note_xy,
            textcoords="axes fraction",
            ha="center",
            va="center",
            multialignment="center",
            fontsize=11,
            fontweight="bold",
            arrowprops={
                "arrowstyle": "->",
                "color": "#D16B47",
                "linewidth": 2,
                "mutation_scale": 20,
                "connectionstyle": "arc3,rad=0.15",
            },
        )

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Cumulative share of original questions\n"
                   "(ranked by number of examples, descending)",
            ylabel="Cumulative share of training examples",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(color="#E5E7EB", linewidth=0.8)
        ax.legend(frameon=False, loc=legend_loc)

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"{n} source questions, {counts.sum()} examples "
          f"(per question: max {sorted_counts[0]}, median {np.median(counts):g}, min {sorted_counts[-1]}; "
          f"{(counts == 1).sum()} with a single example)")
    print(f"Largest gap: {top_x:.1%} of source questions -> {top_y:.1%} of training examples")
    for fraction in (0.01, 0.05, 0.1, 0.2):
        k = max(1, int(np.ceil(n * fraction)))
        print(
            f"Top {fraction:.0%} of source questions: "
            f"{y[k]:.2%} of training examples"
        )
    print(f"Saved {save_path}")


# combined figure: dataset -> (legend label, colour, label offset from its max-gap point)
COMBINED = {
    "metamathqa": ("MetaMathQA", "#648BC1", (0.03, -0.13)),
    "dart-math-hard": ("DART-Math-Hard", "#D16B47", (0.04, -0.035)),
}


def plot_combined(save_path=FIGURES / "source_question_concentration_combined.pdf"):
    """Both datasets' cumulative-share curves on one axis, each with its max-gap point marked."""
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.linewidth": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
        ax.plot([0, 1], [0, 1], color="#9CA3AF", linestyle="--", linewidth=2,
                label="Equal examples per source question")

        for name, (label, color, (dx, dy)) in COMBINED.items():
            counts = source_question_counts(name)
            sorted_counts = np.sort(counts)[::-1]
            n = len(sorted_counts)
            x = np.arange(n + 1) / n
            y = np.concatenate(([0.0], np.cumsum(sorted_counts) / counts.sum()))
            ax.plot(x, y, color=color, linewidth=3, label=label)

            # point farthest above the diagonal
            k = int(np.argmax(y - x))
            top_x, top_y = x[k], y[k]
            ax.scatter(top_x, top_y, color=color, s=45, zorder=3, edgecolor="white", linewidth=1)
            ax.vlines(top_x, 0, top_y, color=color, linestyle=":", linewidth=2)
            ax.hlines(top_y, 0, top_x, color=color, linestyle=":", linewidth=2)
            ax.text(top_x + dx, top_y + dy, f"{top_x:.1%} → {top_y:.1%}",
                    color=color, fontsize=11, fontweight="bold", ha="left", va="center", zorder=4,
                    # white box masks the diagonal / grid lines behind the label
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})
            print(f"{label}: {n} source questions, {counts.sum()} examples; "
                  f"{top_x:.1%} of source questions -> {top_y:.1%} of training examples")

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Cumulative share of original questions\n"
                   "(ranked by number of examples, descending)",
            ylabel="Cumulative share of training examples",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(color="#E5E7EB", linewidth=0.8)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower right",
                  frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved {save_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS) + ["combined"], default="metamathqa")
    args = ap.parse_args()
    if args.dataset == "combined":
        plot_combined()
        return
    counts = source_question_counts(args.dataset)
    spec = DATASETS[args.dataset]
    plot_cumulative_contribution(counts, FIGURES / spec["save_name"],
                                 legend_loc=spec["legend_loc"], note_xy=spec["note_xy"])


if __name__ == "__main__":
    main()
