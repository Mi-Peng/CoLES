import re
import json
import random
from datasets import load_dataset
from collections import defaultdict, Counter
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter

from pathlib import Path


def plot_cumulative_contribution(
    save_path="source_question_concentration.pdf",
):
    ds = load_dataset("meta-math/MetaMathQA", split="train")
    original_counts = Counter(
        sample["original_question"]
        for sample in ds
    )
    counts = np.asarray(
        list(original_counts.values()),
        dtype=np.int64,
    )
    counts = np.asarray(counts, dtype=np.int64)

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
            xytext=(0.82, 0.18),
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
        ax.legend(frameon=False, loc="upper left")

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    for fraction in (0.01, 0.05, 0.1, 0.2):
        k = max(1, int(np.ceil(n * fraction)))
        print(
            f"Top {fraction:.0%} of source questions: "
            f"{y[k]:.2%} of training examples"
        )


def plot_token_lengths(
    ds, 
    save_path="token_length_distribution.png"
):
    lengths = np.asarray([
        len(sample["query"] + sample["response"])
        for sample in ds
    ], dtype=np.int64)

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(
            figsize=(8, 4.8),
            layout="constrained",
        )

        ax.hist(
            lengths,
            bins=60,
            color="#648BC1",
            edgecolor="white",
            linewidth=0.6,
            alpha=0.95,
        )

        ax.axvline(
            lengths.mean(),
            color="#D16B47",
            linewidth=1.8,
            linestyle="--",
            label=f"Mean: {lengths.mean():.1f}",
        )

        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)
        ax.set_title("Query + Response Length Distribution", pad=14)
        ax.set_xlabel("Length")
        ax.set_ylabel("Number of samples (log scale)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.grid(
            axis="y",
            which="major",
            color="#E5E7EB",
            linewidth=0.8,
        )
        ax.legend(frameon=False, loc="upper right")

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return lengths

def source_distribution(ds_repo):
    ds = load_dataset(ds_repo, split="train")
    cter = Counter()
    for sample in tqdm(ds):
        cter[sample["source"]] += 1
    print(cter)


def collect_medqa_acc(path):
    path = Path(path)
    is_pretrain = path.name.lower() == "pretrain"
    results = {}

    for folder in sorted(path.rglob("*")):
        if not folder.is_dir():
            continue

        if not is_pretrain and "medical" not in folder.name.lower():
            continue

        medical_dir = folder / "medical"
        if not medical_dir.is_dir():
            continue

        for json_path in sorted(medical_dir.glob("medical*.json")):
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            results[folder.name] = (
                data["results"]["medqa_4options"]["acc,none"]
            )

    return results


if __name__ == "__main__":
    plot_cumulative_contribution()