"""2x2 grid of continual-learning transfer heatmaps: Llama-3.2-1B / 3B (rows) x Full / LoRA (columns).

Each panel is the heatmap of plot_cl_heatmap.py (base-model strip on top, 6x6 grid of scores after
each training stage, coloured by the change from the base model, diagonal framed) with a caption
underneath naming the model and fine-tuning method. All panels share one colour scale, set to the
largest |change from base| over the four matrices, and one colour bar on the right.

Usage:
    python plot_cl_heatmap_grid.py                      # 2x2: Llama-1B and Llama-3B
    python plot_cl_heatmap_grid.py --models llama3b     # 1x2: one model, Full and LoRA

The colour scale is always set over all four matrices, so figures drawn separately stay comparable.

Output (next to this file):
    cl_transfer_heatmap_grid.pdf               (both models)
    cl_transfer_heatmap_<model>.pdf            (--models <model>)
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("heatmap", HERE / "plot_cl_heatmap.py")
heatmap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(heatmap)

MODEL_NAMES = {"llama1b": "Llama-3.2-1B", "llama3b": "Llama-3.2-3B"}
METHOD_NAMES = {"full": "Full", "lora": "LoRA"}
ROW_LABELS = heatmap.row_labels[1:]
COL_LABELS = heatmap.col_labels


def draw_panel(fig, cell, matrix, cmap, norm, vmax, caption, show_ylabel):
    """Base strip + 6x6 grid inside one gridspec cell; returns the image for the colour bar."""
    inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=cell, height_ratios=[1, 6], hspace=0.08)
    ax_base = fig.add_subplot(inner[0])
    ax_main = fig.add_subplot(inner[1])
    base_scores = matrix[0:1, :]
    cl_scores = matrix[1:, :]
    delta = cl_scores - base_scores

    ax_base.imshow(np.zeros_like(base_scores), cmap=mcolors.ListedColormap(["#f0f2f5"]), aspect="auto")
    for j in range(6):
        ax_base.text(j, 0, f"{base_scores[0, j]:.2f}", ha="center", va="center", color="#222222", fontsize=9)
        ax_base.add_patch(patches.Rectangle((j - 0.5, -0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.2))
    ax_base.set_xticks(np.arange(6))
    ax_base.set_xticklabels(COL_LABELS, fontweight="bold", fontsize=9.5)
    ax_base.xaxis.tick_top()
    ax_base.tick_params(axis="x", length=0, pad=5)
    ax_base.set_yticks([0])
    ax_base.set_yticklabels(["Base"], fontweight="bold", fontsize=9.5)
    ax_base.tick_params(axis="y", length=0, pad=6)
    for spine in ax_base.spines.values():
        spine.set_visible(False)

    im = ax_main.imshow(delta, cmap=cmap, norm=norm, aspect="auto")
    for i in range(6):
        for j in range(6):
            is_diag = i == j
            ax_main.text(
                j, i, f"{cl_scores[i, j]:.2f}", ha="center", va="center",
                color="white" if abs(delta[i, j]) > vmax * 0.62 else "#111111",
                fontweight="bold" if is_diag else "normal",
                fontsize=9.2 if is_diag else 8.8,
            )
            ax_main.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.2))
    for i in range(6):
        ax_main.add_patch(patches.Rectangle((i - 0.48, i - 0.48), 0.96, 0.96, fill=False,
                                            edgecolor="#111111", linewidth=1.6, zorder=4))
    ax_main.set_xticks([])
    ax_main.set_yticks(np.arange(6))
    ax_main.set_yticklabels(ROW_LABELS, fontweight="bold", fontsize=9.5)
    ax_main.tick_params(axis="y", length=0, pad=6)
    if show_ylabel:
        ax_main.set_ylabel("Training Stage", fontweight="bold", labelpad=8)
    for spine in ax_main.spines.values():
        spine.set_visible(False)

    # caption under the panel
    ax_main.text(0.5, -0.07, caption, transform=ax_main.transAxes, ha="center", va="top",
                 fontsize=11.5, fontweight="bold", color="#111111")
    return im


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
    })
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=sorted(MODEL_NAMES), default=["llama1b", "llama3b"])
    args = ap.parse_args()
    panels = []
    for m in args.models:
        for me in ("full", "lora"):
            letter = "abcdefgh"[len(panels)]
            panels.append((m, me, f"({letter}) {MODEL_NAMES[m]}, {METHOD_NAMES[me]}"))
    out_name = ("cl_transfer_heatmap_grid.pdf" if len(args.models) > 1
                else f"cl_transfer_heatmap_{args.models[0]}.pdf")

    # colour scale over all four runs, whatever is drawn
    all_matrices = {key: heatmap.load_matrix(run, key[0]) for key, run in heatmap.RUNS.items()}
    matrices = {(m, me): all_matrices[(m, me)] for m, me, _ in panels}
    vmax = max(np.abs(mat[1:] - mat[0]).max() for mat in all_matrices.values())
    vmax = float(np.ceil(vmax))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")

    n_rows = len(args.models)
    fig = plt.figure(figsize=(13.2, 5.2 * n_rows), dpi=300)
    outer = gridspec.GridSpec(n_rows, 2, figure=fig, left=0.08, right=0.89,
                              top=1 - 0.05 / n_rows, bottom=0.07 / n_rows + 0.06 * (n_rows == 1),
                              wspace=0.24, hspace=0.30)
    im = None
    for k, (model, method, caption) in enumerate(panels):
        im = draw_panel(fig, outer[k // 2, k % 2], matrices[(model, method)], cmap, norm, vmax,
                        caption, show_ylabel=(k % 2 == 0))

    cbar_ax = fig.add_axes([0.915, 0.20, 0.014, 0.58] if n_rows > 1 else [0.915, 0.16, 0.014, 0.66])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Score Change vs. Base ($\Delta$)", fontsize=10.5, labelpad=8)
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_visible(False)

    fig.savefig(HERE / out_name, bbox_inches="tight")
    print(f"shared vmax = {vmax:g}; saved {HERE / out_name}")


if __name__ == "__main__":
    main()
