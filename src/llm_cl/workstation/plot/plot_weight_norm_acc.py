"""Weight norm vs task score: base model and its six single-task fine-tuned models (full SFT or LoRA).

One panel per model (Llama-3.2-1B, Llama-3.2-3B). For each task, a hollow circle marks the base
model and a filled triangle the fine-tuned model trained on that task (y = score on that task);
a dashed line joins the two. The x axis is the weight norm ||theta|| (all base points share one x),
the distance from the base ||theta - theta_base|| (base at 0), or the per-sample gradient norm on
that task's test set, (1/N) sum_i ||g_i||^2 / P, from per_sample_grad_norm.py (log scale).

Weight norms come from <run>/ablation/param_norm.json (param_norm.py); task scores use the same
definitions as plot_sft_dumbbell.py:
    Math = mean(GSM8K, MATH)            Translation = BLEU
    Function calling = F1(Calling, Abstention)
    Code = BigCodeBench Pass@1          Planning = mean(PlanBench, more blocks)
    Safety = mean(DNA, XSTest) with DNA = mean of the two judges, XSTest = F1(RR, 1 - ORR)

Runs: --method full -> output/sft/full/sft_lr1e-5_cosine (lr 1e-5); --method lora -> output/sft/lora/sft_lora_lr1e-4_cosine
(lr 1e-4); both cosine schedule, min_factor 0.1. LoRA uses the merged checkpoint_final/model4inference.

Usage:
    python plot_weight_norm_acc.py              # x = ||theta||
    python plot_weight_norm_acc.py --x delta    # x = ||theta - theta_base|| (base at 0)
    python plot_weight_norm_acc.py --x grad     # x = per-sample gradient norm on the task
    python plot_weight_norm_acc.py --method lora  # LoRA runs instead of full SFT
    python plot_weight_norm_acc.py --method both  # full SFT (triangles) and LoRA (squares) together

Output (next to this file):
    weight_norm_vs_score.pdf           (--x norm)
    weight_delta_vs_score.pdf          (--x delta)
    grad_norm_vs_score.pdf             (--x grad)
    ..._lora.pdf                       (--method lora)
    ..._both.pdf                       (--method both)
"""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

_spec = importlib.util.spec_from_file_location("dumbbell", HERE / "plot_sft_dumbbell.py")
dumbbell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dumbbell)
lr_table = dumbbell.lr_table

MODELS = [("llama1b", "Llama-3.2-1B"), ("llama3b", "Llama-3.2-3B")]
# fine-tuning method -> (run folder, legend label, marker, line style to its base point)
METHODS = {
    "full": ("sft_lr1e-5_cosine", "Full SFT", "^", "--"),
    "lora": ("sft_lora_lr1e-4_cosine", "LoRA", "s", ":"),
}
# --method choice -> (methods drawn, output file suffix)
METHOD_CHOICES = {"full": (["full"], ""), "lora": (["lora"], "_lora"), "both": (["full", "lora"], "_both")}
TASKS = dumbbell.TASKS            # [(task, label), ...]
# Categorical slots 1-6 of the reference palette, one per task, in a fixed order.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def task_score(task, run_dir):
    metrics = dumbbell.READERS[task](run_dir)
    combine = dumbbell.COMBINE.get(task)
    return float(combine(*metrics)) if combine else sum(metrics) / len(metrics)


def norm_value(run_dir, key, task):
    """x value of one model on one task.

    param_norm / delta_norm: from <run>/ablation/param_norm.json (the base has no delta: 0).
    grad: avg_grad_sq_per_param from <run>/ablation/grad_norm_<task>.summary.json
          (per_sample_grad_norm.py), measured on that task's test set.
    """
    ablation = Path(run_dir) / "ablation"
    if key == "grad":
        summary = json.loads((ablation / f"grad_norm_{task}.summary.json").read_text())
        return summary["avg_grad_sq_per_param"]
    return json.loads((ablation / "param_norm.json").read_text()).get(key, 0.0)


# --x choice -> (param_norm.json key, axis label, output file stem)
X_AXES = {
    "norm": ("param_norm", "Weight norm ‖θ‖₂", "weight_norm_vs_score"),
    "delta": ("delta_norm", r"Distance from base ‖θ − $\theta_{\mathrm{base}}$‖₂", "weight_delta_vs_score"),
    "grad": ("grad", "Per-sample gradient (1/N) Σ‖gᵢ‖² / P  (log scale)", "grad_norm_vs_score"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", choices=sorted(X_AXES), default="norm",
                    help="norm: ||theta||; delta: ||theta - theta_base|| (the base sits at 0); "
                         "grad: per-sample squared gradient norm per parameter on the task (log x)")
    ap.add_argument("--method", choices=sorted(METHOD_CHOICES), default="full",
                    help="full: output/sft/full/sft_lr1e-5_cosine; lora: output/sft/lora/sft_lora_lr1e-4_cosine; "
                         "both: full SFT (triangles) and LoRA (squares) in one figure")
    args = ap.parse_args()
    key, xlabel, stem = X_AXES[args.x]
    methods, suffix = METHOD_CHOICES[args.method]

    fig, axes = plt.subplots(1, len(MODELS), figsize=(15, 6.2), squeeze=False)
    axes = axes[0]
    for ax, (prefix, name) in zip(axes, MODELS):
        base_dir = OUT / "pretrain" / prefix
        for (task, label), color in zip(TASKS, COLORS):
            bx, by = norm_value(base_dir, key, task), task_score(task, base_dir)
            ax.scatter([bx], [by], s=130, facecolors="white", edgecolors=color, linewidths=2.4, zorder=3)
            for method in methods:
                folder, method_label, marker, style = METHODS[method]
                run_dir = lr_table.run_dir(folder, prefix, task)
                sx, sy = norm_value(run_dir, key, task), task_score(task, run_dir)
                ax.plot([bx, sx], [by, sy], color="#9a9994", linestyle=style, linewidth=1.4, zorder=1)
                ax.scatter([sx], [sy], s=170 if marker == "^" else 130, marker=marker, color=color,
                           edgecolors="white", linewidths=1.0, zorder=4)
                print(f"{name:14s} {task:14s} {method:4s} base ({bx:.4g}, {by:6.2f})  "
                      f"tuned ({sx:.4g}, {sy:6.2f})")
        ax.set_title(name, fontsize=18, fontweight="bold", color=INK, pad=10)
        ax.set_xlabel(xlabel, fontsize=16, color=INK, labelpad=8)
        ax.set_ylim(-3, 103)
        ax.margins(x=0.06)                # keep the end points clear of the axis edges
        ax.grid(color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        if key == "grad":
            ax.set_xscale("log")              # values span about three orders of magnitude
        else:
            ax.ticklabel_format(axis="x", useOffset=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9a9994")
        ax.tick_params(labelsize=14, colors=INK, length=4)
    axes[0].set_ylabel("Task score (% / BLEU)", fontsize=16, color=INK, labelpad=8)

    # Task colours as short lines, so they cannot be mistaken for the LoRA squares.
    task_handles = [Line2D([], [], linestyle="-", linewidth=5, color=c, label=label)
                    for (_, label), c in zip(TASKS, COLORS)]
    marker_handles = [Line2D([], [], marker="o", linestyle="None", markersize=11, markerfacecolor="white",
                             markeredgecolor=MUTED, markeredgewidth=2.2, label="Base")]
    for method in methods:
        _, method_label, marker, style = METHODS[method]
        marker_handles.append(Line2D([0, 1], [0, 0], marker=marker, linestyle=style, linewidth=1.4,
                                     markersize=12 if marker == "^" else 11, color=MUTED,
                                     label=method_label))
    fig.legend(handles=task_handles, loc="upper center", ncol=len(task_handles), frameon=False,
               fontsize=14, bbox_to_anchor=(0.5, 1.07), columnspacing=1.6, handlelength=1.4,
               handletextpad=0.5)
    fig.legend(handles=marker_handles, loc="upper center", ncol=len(marker_handles), frameon=False,
               fontsize=14, bbox_to_anchor=(0.5, 1.005), columnspacing=2.2, handlelength=2.2,
               handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for ext in ("pdf",):
        fig.savefig(HERE / f"{stem}{suffix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
