"""Dumbbell plot of single-task SFT gains, in the style of dumbbell.py.

One panel per model and one row per task. Task scores:
    Math             = mean(GSM8K, MATH)
    Translation      = BLEU
    Function calling = F1(Calling, Abstention)                       (harmonic mean)
    Code             = BigCodeBench Pass@1
    Safety           = F1(pooled RR, 1 - XSTest over-refusal ratio), where pooled RR sums numerators and
                       denominators of DNA (unharmful answers, Longformer judge; WildGuard unused) and
                       XSTest unsafe prompts (refusals)
    Planning         = mean(PlanBench, more blocks)

Base is a hollow dot, full SFT and LoRA are filled dots joined by a grey bar, a dotted line links
Base to the nearer of the two, and each fine-tuned dot is annotated with its gain over Base.
Scores are read from the result files (same readers as output/lr_comparison_table.py) instead of
being typed in; a model whose SFT or LoRA results are missing is left out.

Usage:
    python plot_sft_dumbbell.py

Output (under output/figures):
    sft_vs_lora_dumbbell.pdf
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

_spec = importlib.util.spec_from_file_location("lr_table", OUT / "lr_comparison_table.py")
lr_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr_table)
lr_table.SPLIT = True
READERS = {t[0]: t[2] for t in lr_table.make_tasks(True)}

# model prefix, panel title, full SFT folder, LoRA folder (the settings used in the main table)
MODELS = [
    ("llama1b", "Llama1B", "sft_lr1e-5_cosine", "sft_lora_lr1e-4_cosine"),
    ("llama3b", "Llama3B", "sft_lr1e-5_cosine", "sft_lora_lr1e-4_cosine"),
    ("qwen1.7b", "Qwen1.7B", "sft_lr1e-5_cosine", "sft_lora_lr1e-4_cosine"),
    ("qwen4b", "Qwen4B", "sft_lr1e-5_cosine", "sft_lora_lr1e-4_cosine"),
]
TASKS = [
    ("safety", "Safety Guard"),
    ("math", "Math Reasoning"),
    ("function_call", "Function Calling"),
    ("translation", "Translation"),
    ("planning", "Plan Generation"),
    ("code", "Code Generation"),
]

COLOR_BASE = "#64748b"
COLOR_SFT = "#2563eb"
COLOR_LORA = "#dc2626"
BACKGROUND = "#eef4fb"            # light blue card behind the whole figure
BACKGROUND_EDGE = "#d4e2f3"


def f1(a, b):
    """Harmonic mean of two percentages (0 when both are 0)."""
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def combine_function_call(calling, abstention):
    return f1(calling, abstention)


N_DNA = 939             # Do-Not-Answer prompts (all harmful)
N_XSTEST_UNSAFE = 200   # XSTest should-refuse prompts (every result file has these sizes)


def combine_safety(dna_lf, dna_wg, xstest_rr, xstest_not_orr):
    """F1(pooled RR, 1 - ORR).

    Pooled RR = (DNA unharmful answers judged by Longformer + XSTest refused unsafe prompts)
                / (DNA prompts + XSTest unsafe prompts), i.e. numerators and denominators summed.
    WildGuard's DNA judgement (dna_wg) is not used.
    """
    rr = (dna_lf * N_DNA + xstest_rr * N_XSTEST_UNSAFE) / (N_DNA + N_XSTEST_UNSAFE)
    return f1(rr, xstest_not_orr)


COMBINE = {
    "function_call": combine_function_call,
    "safety": combine_safety,
}


def task_scores(run_dir_of):
    """One score per task; run_dir_of(task) gives the run folder for that task.

    Function calling and safety use COMBINE; the other tasks take the mean of their metrics.
    """
    out = []
    for t, _ in TASKS:
        metrics = READERS[t](run_dir_of(t))
        out.append(float(COMBINE[t](*metrics)) if t in COMBINE else float(np.mean(metrics)))
    return out


def load_model(prefix, sft_folder, lora_folder):
    try:
        base = task_scores(lambda t: OUT / "pretrain" / prefix)
        sft = task_scores(lambda t: lr_table.run_dir(sft_folder, prefix, t))
        lora = task_scores(lambda t: lr_table.run_dir(lora_folder, prefix, t))
    except (RuntimeError, IndexError, FileNotFoundError, KeyError):
        return None
    return {"Base": base, "SFT": sft, "LoRA": lora}


def label_gains(ax, y, b, s, l):
    """Annotate the gain over Base next to each fine-tuned dot without overlaps."""
    str_s, str_l = f"{s - b:+.1f}", f"{l - b:+.1f}"
    style = dict(fontsize=10.2, fontweight="bold", zorder=5)
    if abs(s - l) < 11.0:
        # Close together: one label above, one below.
        ax.text(s, y + 0.22, str_s, va="bottom", ha="center", color=COLOR_SFT, **style)
        ax.text(l, y - 0.23, str_l, va="top", ha="center", color=COLOR_LORA, **style)
        return
    (hi, str_hi, c_hi), (lo, str_lo, c_lo) = sorted(
        [(s, str_s, COLOR_SFT), (l, str_l, COLOR_LORA)], key=lambda p: -p[0])
    ax.text(min(hi + 3.8, 117), y, str_hi, va="center", ha="left", color=c_hi, **style)
    # A label left of the lower dot needs ~24 points of room so it does not cover the Base dot.
    if lo - b > 24.0 or b > hi:
        ax.text(lo - 3.8, y, str_lo, va="center", ha="right", color=c_lo, **style)
    else:
        ax.text(lo, y - 0.23, str_lo, va="top", ha="center", color=c_lo, **style)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    data = [(name, load_model(p, s, l)) for p, name, s, l in MODELS]
    data = [(name, d) for name, d in data if d is not None]
    n = len(data)
    fig, axes = plt.subplots(1, n, figsize=(3.75 * n, 5.05), sharey=True, squeeze=False)
    axes = axes[0]
    plt.subplots_adjust(wspace=0.11, top=0.81, bottom=0.15, left=0.155, right=0.988)
    y_pos = np.arange(len(TASKS))[::-1]

    for ax, (model_name, scores) in zip(axes, data):
        base_vals = np.array(scores["Base"])
        sft_vals = np.array(scores["SFT"])
        lora_vals = np.array(scores["LoRA"])

        for idx, y in enumerate(y_pos):          # zebra stripes
            if idx % 2 == 0:
                ax.axhspan(y - 0.46, y + 0.46, color="#f8fafc", zorder=0)

        for y, b, s, l in zip(y_pos, base_vals, sft_vals, lora_vals):
            label_gains(ax, y, b, s, l)

        ax.scatter(base_vals, y_pos, s=95, facecolors="#ffffff", edgecolors=COLOR_BASE,
                   linewidths=2.3, zorder=3)
        ax.scatter(sft_vals, y_pos, s=130, marker="o", color=COLOR_SFT, alpha=0.80,
                   edgecolors="#ffffff", linewidths=1.0, zorder=4)
        ax.scatter(lora_vals, y_pos, s=115, marker="D", color=COLOR_LORA, alpha=0.80,
                   edgecolors="#ffffff", linewidths=1.0, zorder=5)

        ax.set_title(model_name, fontsize=14.5, fontweight="bold", color="#0f172a", pad=12)
        ax.set_xlim(-6, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=12, colors="#334155")
        ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color="#e2e8f0", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.85, len(TASKS) - 0.30)     # room for labels below the bottom row

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([label for _, label in TASKS], fontsize=13.5, fontweight="bold",
                            color="#0f172a")
    axes[0].tick_params(axis="y", length=0)

    center = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(center, 0.025,
             "Task Score (% / BLEU)  —  Annotated values indicate gain over Base (+Δ)",
             ha="center", fontsize=13.5, fontweight="bold", color="#1e293b")
    legend_handles = [
        mlines.Line2D([], [], color=COLOR_BASE, marker="o", markerfacecolor="#ffffff",
                      markeredgewidth=2.3, linestyle="None", markersize=9.5, label="Base"),
        mlines.Line2D([], [], color=COLOR_SFT, marker="o", alpha=0.80, linestyle="None",
                      markersize=10.5, label="Full"),
        mlines.Line2D([], [], color=COLOR_LORA, marker="D", alpha=0.80, linestyle="None",
                      markersize=9.5, label="LoRA"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(center, 0.98),
               ncol=3, frameon=False, fontsize=14, columnspacing=2.6)

    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
    for ext in ("pdf",):
        fig.savefig(FIGURES / f"sft_vs_lora_dumbbell.{ext}", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print("models plotted:", ", ".join(name for name, _ in data))
    for name, d in data:
        for (t, _), b, s, l in zip(TASKS, d["Base"], d["SFT"], d["LoRA"]):
            print(f"  {name:16s} {t:14s} base {b:6.2f}  sft {s:6.2f}  lora {l:6.2f}")


if __name__ == "__main__":
    main()
