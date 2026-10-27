import re
import json
import random
from datasets import load_dataset
from collections import defaultdict, Counter
from tqdm import tqdm
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator



def plot_queries_per_original(
    ds,
    save_path="queries_per_original.png",
):
    original_counts = Counter()
    for sample in ds:
        original = sample["original_question"]
        original_counts[original] += 1
    counts = np.asarray(list(original_counts.values()), dtype=np.int64)

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")

        low, high = int(counts.min()), int(counts.max())
        bin_width = max(1, int(np.ceil((high - low + 1) / 60)))
        bins = np.arange(low - 0.5, high + bin_width + 0.5, bin_width)

        ax.hist(
            counts,
            bins=bins,
            color="#648BC1",
            edgecolor="white",
            linewidth=0.6,
            alpha=0.95,
        )

        ax.axvline(
            counts.mean(),
            color="#D16B47",
            linewidth=1.8,
            linestyle="--",
            label=f"Mean: {counts.mean():.1f}",
        )

        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)

        ax.set_title("Queries per Original Question", pad=14)
        ax.set_xlabel("Number of queries per original question")
        ax.set_ylabel("Number of original questions (log scale)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.grid(axis="y", which="major", color="#E5E7EB", linewidth=0.8)
        ax.legend(frameon=False, loc="upper right")

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return counts


def plot_token_lengths(
    ds, 
    save_path="token_length_distribution.png"
):
    lengths = np.asarray([
        len((sample["query"] + sample["response"]).split())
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
        ax.set_xlabel("Length (whitespace-separated tokens)")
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

