"""Training loss of full SFT at lr 1e-5: constant vs cosine schedule (min_factor 0.1).

Rows are models (Llama-3.2-1B, Llama-3.2-3B), columns are the six tasks. Each panel shows the
per-step loss as a faint line and its exponential moving average as a solid line.

Usage:
    python plot_loss_schedule.py

Output (next to this file):
    loss_schedule_lr1e-5.pdf
"""

import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

MODELS = [("llama1b", "Llama-3.2-1B"), ("llama3b", "Llama-3.2-3B")]
TASKS = [
    ("safety", "Safety"),
    ("math", "Math"),
    ("function_call", "Function calling"),
    ("translation", "Translation"),
    ("planning", "Planning"),
    ("code", "Code"),
]
# Categorical slots 1 and 2 of the reference palette; line style is a second cue.
RUNS = [
    ("sft_lr1e-5", "Constant", "#2a78d6", "-"),
    ("sft_lr1e-5_cosine", "Cosine (min 0.1)", "#eb6834", "--"),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

STEP_RE = re.compile(r"Global_Step:\[(\d+)/(\d+)\].*?Loss:([0-9.eE+-]+)")


def load_loss(folder, model, task):
    runs = sorted(glob.glob(str(OUT / "sft" / "full" / folder / f"{model}_{task}_20*")))
    if len(runs) != 1:
        raise RuntimeError(f"expected one run for {folder} {model} {task}, found {runs}")
    steps, losses = [], []
    with open(Path(runs[0]) / "train_log_rank0.log", encoding="utf-8") as f:
        for line in f:
            m = STEP_RE.search(line)
            if m:
                steps.append(int(m[1]))
                losses.append(float(m[3]))
    # The last optimizer step accumulates fewer micro-batches than the others, but its loss is still
    # divided by the full accumulation count, so it is artificially low. Drop it.
    return np.asarray(steps[:-1]), np.asarray(losses[:-1])


def ema(values, span):
    """Bias-corrected exponential moving average with the given span (in steps)."""
    alpha = 2 / (span + 1)
    out, acc, weight = np.empty_like(values), 0.0, 0.0
    for i, v in enumerate(values):
        acc = (1 - alpha) * acc + alpha * v
        weight = (1 - alpha) * weight + alpha
        out[i] = acc / weight
    return out


def main():
    fig, axes = plt.subplots(len(MODELS), len(TASKS), figsize=(17, 5.6))
    for r, (model, model_name) in enumerate(MODELS):
        for c, (task, task_name) in enumerate(TASKS):
            ax = axes[r, c]
            smoothed_all, tail_means = [], []
            for folder, label, color, style in RUNS:
                steps, loss = load_loss(folder, model, task)
                span = max(5, len(steps) // 25)
                smoothed = ema(loss, span)
                smoothed_all.append(smoothed)
                tail_means.append(loss[-max(1, len(loss) // 10):].mean())
                ax.plot(steps, loss, color=color, alpha=0.18, linewidth=0.8)
                ax.plot(steps, smoothed, color=color, linestyle=style, linewidth=2, label=label)
            # Mean raw loss over the last 10% of steps, in text ink (the legend carries identity).
            ax.text(0.97, 0.95,
                    f"last 10%\nconst {tail_means[0]:.3f}\ncos   {tail_means[1]:.3f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                    color=INK, family="monospace", linespacing=1.3)

            # Focus on the converged part: skip the first 5% of steps, which dwarf the rest.
            tail = np.concatenate([s[len(s) // 20:] for s in smoothed_all])
            low, high = tail.min(), tail.max()
            pad = 0.15 * (high - low)
            ax.set_ylim(low - pad, high + 2 * pad)

            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#9a9994")
            ax.tick_params(labelsize=9, colors=MUTED, length=3)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(task_name, fontsize=12, color=INK, fontweight="bold")
            if r == len(MODELS) - 1:
                ax.set_xlabel("Optimizer step", fontsize=10, color=MUTED)
            if c == 0:
                ax.set_ylabel(f"{model_name}\nTraining loss", fontsize=11, color=INK)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("pdf",):
        fig.savefig(HERE / f"loss_schedule_lr1e-5.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
