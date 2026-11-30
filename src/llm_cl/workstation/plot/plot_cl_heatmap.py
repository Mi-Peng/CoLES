"""Continual-learning transfer heatmap (cosine-schedule CL runs, Full or LoRA).

Top strip: base-model scores. Main 6x6 grid: score on each task (columns) after each training
stage (rows), coloured by the change from the base model (blue = below base, red = above base) and
annotated with the absolute score; the diagonal (the task just trained) is framed.

Scores are read from the result files with the task-score definitions of cl_matrix.py /
plot_sft_dumbbell.py (Math = mean(GSM8K, MATH); Function call = F1(Calling, Abstention);
Safety = mean(DNA Longformer, XSTest F1); Planning = mean(PlanBench, more blocks); Translation =
BLEU; Code = BigCodeBench Pass@1).

Usage:
    python plot_cl_heatmap.py --model llama3b --method full
    python plot_cl_heatmap.py --model llama1b --method lora --vmax 75
    --vmax fixes the colour scale (|change from base|); give the same value to every figure that
    will be compared side by side. Without it each figure uses its own largest |change|.

Output (next to this file):
    cl_transfer_heatmap_<model>_<method>.pdf
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

_spec = importlib.util.spec_from_file_location("cl_matrix", OUT / "cl_matrix.py")
cl_matrix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl_matrix)

# (model, method) -> CL run directory (cosine schedule; Full lr 1e-5, LoRA lr 1e-4)
RUNS = {
    ("llama1b", "full"): OUT / "cl_cosine" / "llama1b_2026-11-23_18-53-52",
    ("llama1b", "lora"): OUT / "cl_shared_lora_cosine" / "llama1b_lora_2026-11-23_18-53-52",
    ("llama3b", "full"): OUT / "cl_cosine" / "llama3b_2026-11-23_18-39-03",
    ("llama3b", "lora"): OUT / "cl_shared_lora_cosine" / "llama3b_lora_2026-11-23_18-39-04",
}

row_labels = ["Base", "T1 (Safe)", "T2 (Math)", "T3 (Func)", "T4 (Trans)", "T5 (Plan)", "T6 (Code)"]
col_labels = ["Safety", "Math", "Func. call", "Trans.", "Planning", "Code"]


def load_matrix(run, model):
    rows = [OUT / "pretrain" / model] + sorted(Path(run).glob("0*"))
    m = np.array([[cl_matrix.score(r, t) for t in cl_matrix.ORDER] for r in rows], dtype=float)
    if np.isnan(m).any():
        raise ValueError(f"{run}: matrix has missing scores")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted({m for m, _ in RUNS}), default="llama3b")
    ap.add_argument("--method", choices=["full", "lora"], default="full")
    ap.add_argument("--vmax", type=float, default=None, help="fixed colour-scale limit (default: this figure's max |change|)")
    args = ap.parse_args()
    run = RUNS[(args.model, args.method)]
    out_name = f"cl_transfer_heatmap_{args.model}_{args.method}.pdf"

    # ==========================================
    # 1. Data (7 rows: Base + 6 training stages; 6 columns: evaluated tasks)
    # ==========================================
    matrix = load_matrix(run, args.model)
    base_scores = matrix[0:1, :]      # (1, 6)
    cl_scores = matrix[1:, :]         # (6, 6)
    delta_scores = cl_scores - base_scores

    # ==========================================
    # 2. Style
    # ==========================================
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
    })

    fig, (ax_base, ax_main) = plt.subplots(
        2, 1,
        figsize=(6.2, 4.9),
        dpi=300,
        gridspec_kw={"height_ratios": [1, 6], "hspace": 0.08}
    )

    # --- Base row on top ---
    ax_base.imshow(np.zeros_like(base_scores), cmap=mcolors.ListedColormap(["#f0f2f5"]), aspect="auto")
    for j in range(6):
        ax_base.text(
            j, 0, f"{base_scores[0, j]:.2f}",
            ha="center", va="center", color="#222222", fontsize=9
        )
        ax_base.add_patch(patches.Rectangle((j - 0.5, -0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.2))

    ax_base.set_xticks(np.arange(6))
    ax_base.set_xticklabels(col_labels, fontweight="bold", fontsize=9.5)
    ax_base.xaxis.tick_top()
    ax_base.tick_params(axis="x", length=0, pad=5)
    ax_base.set_yticks([0])
    ax_base.set_yticklabels(["Base"], fontweight="bold", fontsize=9.5)
    ax_base.tick_params(axis="y", length=0, pad=6)
    for spine in ax_base.spines.values():
        spine.set_visible(False)

    # --- 6x6 grid coloured by the change from base, annotated with the absolute score ---
    vmax = args.vmax if args.vmax is not None else np.max(np.abs(delta_scores))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")

    im = ax_main.imshow(delta_scores, cmap=cmap, norm=norm, aspect="auto")

    for i in range(6):
        for j in range(6):
            val = cl_scores[i, j]
            d_val = delta_scores[i, j]
            text_color = "white" if abs(d_val) > vmax * 0.62 else "#111111"
            is_diag = (i == j)
            ax_main.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=text_color,
                fontweight="bold" if is_diag else "normal",
                fontsize=9.2 if is_diag else 8.8
            )
            ax_main.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.2))

    # Frame the diagonal: the task just trained
    for i in range(6):
        ax_main.add_patch(
            patches.Rectangle((i - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#111111", linewidth=1.6, zorder=4)
        )

    ax_main.set_xticks([])
    ax_main.set_yticks(np.arange(6))
    ax_main.set_yticklabels(row_labels[1:], fontweight="bold", fontsize=9.5)
    ax_main.tick_params(axis="y", length=0, pad=6)
    ax_main.set_ylabel("Training Stage", fontweight="bold", labelpad=8)
    for spine in ax_main.spines.values():
        spine.set_visible(False)

    # --- Colorbar: change from base ---
    cbar_ax = fig.add_axes([0.92, 0.12, 0.022, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Score Change vs. Base ($\Delta$)", fontsize=9, labelpad=6)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)

    plt.savefig(HERE / out_name, bbox_inches="tight")
    print(np.round(matrix, 2))
    print(f"Saved {HERE / out_name}")


if __name__ == "__main__":
    main()
