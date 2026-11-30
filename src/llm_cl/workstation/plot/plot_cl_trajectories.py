"""Continual-learning task trajectories: Full vs LoRA on Llama-3.2-3B (cosine schedule).

Six panels, one per evaluated task. Each panel follows that task's score through the training
sequence (Base, then after each of the six stages); the shaded area is before the task is trained
and the dashed line marks the stage that trains it. The dotted line is the single-task SFT score of
the same task (Full, lr 1e-5, cosine) as a reference.

Scores are read from the result files with the task-score definitions of cl_matrix.py /
plot_sft_dumbbell.py (Math = mean(GSM8K, MATH); Function call = F1(Calling, Abstention);
Safety = mean(DNA Longformer, XSTest F1); Planning = mean(PlanBench, more blocks); Translation =
BLEU; Code = BigCodeBench Pass@1).

Usage:
    python plot_cl_trajectories.py

Output (next to this file):
    cl_task_trajectories.pdf
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

_spec = importlib.util.spec_from_file_location("cl_matrix", OUT / "cl_matrix.py")
cl_matrix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl_matrix)

FULL_RUN = OUT / "cl_cosine" / "llama3b_2026-11-23_18-39-03"
LORA_RUN = OUT / "cl_shared_lora_cosine" / "llama3b_lora_2026-11-23_18-39-04"
SFT_FOLDER = "sft_lr1e-5_cosine"          # single-task reference
MODEL = "llama3b"

# ==========================================
# 1. Data (7 rows: Base + 6 training stages; 6 columns: evaluated tasks)
# ==========================================
steps = ["Base", "T1\n(Safe)", "T2\n(Math)", "T3\n(Func)", "T4\n(Trans)", "T5\n(Plan)", "T6\n(Code)"]
tasks = ["Safety", "Math", "Function Call", "Translation", "Planning", "Code"]
ORDER = cl_matrix.ORDER                   # safety, math, function_call, translation, planning, code


def load_matrix(run):
    rows = [OUT / "pretrain" / MODEL] + sorted(Path(run).glob("0*"))
    m = np.array([[cl_matrix.score(r, t) for t in ORDER] for r in rows], dtype=float)
    if np.isnan(m).any():
        raise ValueError(f"{run}: matrix has missing scores")
    return m


full_sft_matrix = load_matrix(FULL_RUN)
lora_matrix = load_matrix(LORA_RUN)
lr_table = cl_matrix.dumbbell.lr_table
single_task_oracle = [cl_matrix.score(lr_table.run_dir(SFT_FOLDER, MODEL, t), t) for t in ORDER]

# ==========================================
# 2. Publication style
# ==========================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.2), dpi=300)
axes = axes.flatten()

x = np.arange(len(steps))
color_full = "#1f77b4"
color_lora = "#d95f02"
color_oracle = "#666666"

for idx, ax in enumerate(axes):
    train_step_idx = idx + 1  # task idx is trained at step idx + 1

    # 1. Shade the stages before the task is trained
    ax.axvspan(-0.3, train_step_idx, color="#f2f4f7", alpha=0.85, zorder=0)

    # 2. Dashed line at the stage that trains this task
    ax.axvline(x=train_step_idx, color="#555555", linestyle="--", linewidth=1.0, zorder=1)

    # 3. Single-task SFT reference
    if single_task_oracle is not None:
        ax.axhline(
            y=single_task_oracle[idx],
            color=color_oracle,
            linestyle=":",
            linewidth=1.1,
            label="Single-Task SFT" if idx == 0 else "",
            zorder=1,
        )

    # 4. Full and LoRA trajectories
    ax.plot(
        x, full_sft_matrix[:, idx],
        color=color_full, marker="o", markersize=4.5, linewidth=1.8,
        label="Full SFT" if idx == 0 else "", zorder=3
    )
    ax.plot(
        x, lora_matrix[:, idx],
        color=color_lora, marker="s", markersize=4.2, linewidth=1.8, linestyle="-",
        label="LoRA" if idx == 0 else "", zorder=3
    )

    # 5. "Trained" label at the top of the dashed line
    y_max = max(
        full_sft_matrix[:, idx].max(),
        lora_matrix[:, idx].max(),
        single_task_oracle[idx] if single_task_oracle else 0
    )
    upper_lim = min(105, max(45, y_max * 1.18))
    ax.set_ylim(-3, upper_lim)
    ax.set_xlim(-0.3, len(steps) - 0.7)

    ax.text(
        train_step_idx, upper_lim * 0.94, " Trained",
        fontsize=7.5, color="#444444", ha="left" if train_step_idx < 5 else "right",
        va="top", style="italic"
    )

    # 6. Titles and grid
    ax.set_title(f"Task {idx+1}: {tasks[idx]}", fontweight="bold", pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels(steps)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    if idx % 3 == 0:
        ax.set_ylabel("Score (%)")

# ==========================================
# 3. Shared legend and export
# ==========================================
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=3,
    frameon=False,
    columnspacing=2.0
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(HERE / "cl_task_trajectories.pdf", bbox_inches="tight")
print("full:\n", np.round(full_sft_matrix, 2))
print("lora:\n", np.round(lora_matrix, 2))
print("single-task:", np.round(single_task_oracle, 2))
print(f"Saved {HERE / 'cl_task_trajectories.pdf'}")
