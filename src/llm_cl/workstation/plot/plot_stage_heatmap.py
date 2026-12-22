"""Stage-wise 6x6 heatmap with detached top Base row for continual learning trajectories.

Generates two color-scaling variants:
  1. global  : single coolwarm scale (0 to max score), matching the reference style.
  2. colnorm : per-column normalized coolwarm (score / column peak, 0 to 1) with raw scores
               annotated in every cell, so tasks with different score ranges (e.g., Safety vs.
               Math/Planning) all show clear cool-to-warm dynamics.

Usage:
    python src/llm_cl/workstation/plot/plot_stage_heatmap.py
"""

import glob
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parents[4] / "output"

_spec = importlib.util.spec_from_file_location("dumbbell", HERE / "plot_sft_dumbbell.py")
dumbbell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dumbbell)

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]
TASK_LABELS = ["Safety", "Math", "Func.", "Trans.", "Plan", "Code"]
STAGE_LABELS = ["After Safety", "After Math", "After Func.", "After Trans.", "After Plan", "After Code"]


def task_score(stage_dir: Path, task: str) -> float:
    metrics = dumbbell.READERS[task](stage_dir)
    comb = dumbbell.COMBINE.get(task)
    return float(comb(*metrics)) if comb else float(np.mean(metrics))


def load_base_and_matrix(prefix="llama1b", run_glob="cl_cosine"):
    # Load Base row via dumbbell helper
    prefix_, _, sft_f, lora_f = [m for m in dumbbell.MODELS if m[0] == prefix][0]
    bm = dumbbell.load_model(prefix_, sft_f, lora_f)
    tmap = {k: bm["Base"][i] for i, (k, _) in enumerate(dumbbell.TASKS)}
    base_row = np.array([tmap[t] for t in ORDER], dtype=float)

    rd = Path(sorted(glob.glob(f"{OUT}/{run_glob}/{prefix}_*"))[-1])
    mat = np.array([[task_score(rd / st, t) for t in ORDER] for st in STAGES], dtype=float)
    return base_row, mat


from matplotlib.colors import LinearSegmentedColormap


def _soft_coolwarm():
    """Slightly lifted endpoints of coolwarm so uniform black text stays legible on every cell."""
    base = plt.get_cmap("coolwarm")
    return LinearSegmentedColormap.from_list(
        "soft_coolwarm", base(np.linspace(0.08, 0.90, 256))
    )


def _text_color(rgba):
    return "#000000"


def plot_heatmap(prefix="llama1b", title="Llama1B (seqFull)", mode="global",
                 out_pdf: Path = None, extra_png: Path = None, *, scores=None):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    base_row, mat = load_base_and_matrix(prefix) if scores is None else scores
    all_mat = np.vstack([base_row[None, :], mat])  # 7 x 6

    cmap = _soft_coolwarm()
    if mode == "global":
        vmin, vmax = 0.0, max(90.0, float(np.ceil(all_mat.max() / 10.0) * 10.0))
        norm_base = base_row[None, :]
        norm_mat = mat
        cbar_label = "Score (% / BLEU)"
    elif mode == "colnorm":
        col_max = np.maximum(all_mat.max(axis=0, keepdims=True), 1e-6)
        vmin, vmax = 0.0, 1.0
        norm_base = base_row[None, :] / col_max
        norm_mat = mat / col_max
        cbar_label = "Relative to Column Peak"
    else:
        raise ValueError(mode)

    fig = plt.figure(figsize=(4.20, 4.05))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.0, 6.0],
        width_ratios=[1.0, 0.058],
        hspace=0.14,
        wspace=0.06,
        left=0.23, right=0.89, top=0.91, bottom=0.14,
    )
    ax_base = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_cbar = fig.add_subplot(gs[:, 1])

    # ---- Top detached Base row (1 x 6) ----
    ax_base.imshow(norm_base, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for j in range(6):
        val = base_row[j]
        nv = (norm_base[0, j] - vmin) / (vmax - vmin)
        ax_base.text(
            j, 0, f"{val:.1f}",
            ha="center", va="center", fontsize=7.6, fontweight="semibold",
            color=_text_color(cmap(nv)),
        )
    ax_base.set_xticks([])
    ax_base.set_yticks([0])
    ax_base.set_yticklabels(["Base"], fontsize=8.0, fontweight="bold", color="#0f172a")
    ax_base.tick_params(axis="y", length=3, pad=3)
    ax_base.set_title(title, fontsize=9.2, fontweight="bold", color="#0f172a", pad=7)
    # Subtle vertical cell separators
    for x in np.arange(0.5, 5.5, 1.0):
        ax_base.axvline(x, color="white", linewidth=0.7, alpha=0.65)

    # ---- Main 6 x 6 stage matrix ----
    im = ax_main.imshow(norm_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(6):
        for j in range(6):
            val = mat[i, j]
            nv = (norm_mat[i, j] - vmin) / (vmax - vmin)
            is_diag = (i == j)
            ax_main.text(
                j, i, f"{val:.1f}",
                ha="center", va="center",
                fontsize=7.6,
                fontweight="bold" if is_diag else "medium",
                color=_text_color(cmap(nv)),
            )
            if is_diag:
                rect = patches.Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    linewidth=1.25, edgecolor="#0f172a", facecolor="none", zorder=5,
                )
                ax_main.add_patch(rect)

    for x in np.arange(0.5, 5.5, 1.0):
        ax_main.axvline(x, color="white", linewidth=0.7, alpha=0.65)
        ax_main.axhline(x, color="white", linewidth=0.7, alpha=0.65)

    ax_main.set_xticks(np.arange(6))
    ax_main.set_xticklabels(TASK_LABELS, fontsize=7.8, fontweight="bold", color="#0f172a")
    ax_main.set_yticks(np.arange(6))
    ax_main.set_yticklabels(STAGE_LABELS, fontsize=7.8, color="#1e293b")
    ax_main.tick_params(axis="both", length=3, pad=3.5)
    ax_main.set_xlabel("Evaluated Task", fontsize=8.2, fontweight="bold", color="#334155", labelpad=5)

    # ---- Colorbar ----
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=7.4, colors="#334155", length=2.5)
    if mode == "colnorm":
        cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    else:
        cbar.set_label(cbar_label, fontsize=7.8, color="#334155", labelpad=5)

    fig.patch.set_facecolor("white")
    if out_pdf is None:
        out_pdf = FIGURES / f"stage_heatmap_{prefix}_{mode}.pdf"
    fig.savefig(out_pdf, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


MODELS = [
    ("llama1b", "Llama1B"),
    ("llama3b", "Llama3B"),
    ("qwen1.7b", "Qwen1.7B"),
    ("qwen4b", "Qwen4B"),
]


def plot_appendix_2x4(out_pdf: Path = None, extra_png: Path = None):
    """ICML full-width (6.75 in) Appendix figure: Base strip + seqFull (row 1) + seqLoRA (row 2)
    across all four models, normalized per (model, task) peak across {Base, seqFull, seqLoRA}."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.70,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    cmap = _soft_coolwarm()
    short_stages = ["T1 Safety", "T2 Math", "T3 Func.", "T4 Trans.", "T5 Plan", "T6 Code"]
    short_tasks = ["Saf", "Math", "Func", "Tran", "Plan", "Code"]

    fig = plt.figure(figsize=(6.75, 4.18))
    gs = gridspec.GridSpec(
        3, 5,
        height_ratios=[1.0, 6.0, 6.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.11],
        hspace=0.18,
        wspace=0.075,
        left=0.118, right=0.935, top=0.935, bottom=0.095,
    )

    last_im = None
    ax_full_0 = None
    ax_lora_0 = None

    for col, (prefix, m_title) in enumerate(MODELS):
        base_row, mat_full = load_base_and_matrix(prefix, "cl_cosine")
        _, mat_lora = load_base_and_matrix(prefix, "cl_shared_lora_cosine")

        # Per-(model, task) peak across Base, seqFull, and seqLoRA so both methods share color scale
        col_max = np.maximum(
            np.vstack([base_row[None, :], mat_full, mat_lora]).max(axis=0, keepdims=True),
            1e-6,
        )
        n_base = base_row[None, :] / col_max
        n_full = mat_full / col_max
        n_lora = mat_lora / col_max

        # ---- Row 0: Detached Base strip ----
        ax_b = fig.add_subplot(gs[0, col])
        ax_b.imshow(n_base, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for j in range(6):
            ax_b.text(
                j, 0, f"{base_row[j]:.1f}",
                ha="center", va="center", fontsize=5.0, fontweight="semibold",
                color=_text_color(cmap(n_base[0, j])),
            )
        for x in np.arange(0.5, 5.5, 1.0):
            ax_b.axvline(x, color="white", linewidth=0.5, alpha=0.65)
        ax_b.set_xticks([])
        ax_b.set_title(m_title, fontsize=7.6, fontweight="bold", color="#0f172a", pad=4.5)
        if col == 0:
            ax_b.set_yticks([0])
            ax_b.set_yticklabels(["Base"], fontsize=6.4, fontweight="bold", color="#0f172a")
            ax_b.tick_params(axis="y", length=2.2, pad=2.2)
        else:
            ax_b.set_yticks([])

        # ---- Row 1: seqFull & Row 2: seqLoRA ----
        for r_idx, (mat, n_mat) in enumerate([(mat_full, n_full), (mat_lora, n_lora)], start=1):
            ax = fig.add_subplot(gs[r_idx, col])
            if col == 0 and r_idx == 1:
                ax_full_0 = ax
            if col == 0 and r_idx == 2:
                ax_lora_0 = ax

            im = ax.imshow(n_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
            last_im = im
            for i in range(6):
                for j in range(6):
                    is_diag = (i == j)
                    ax.text(
                        j, i, f"{mat[i, j]:.1f}",
                        ha="center", va="center",
                        fontsize=4.9,
                        fontweight="bold" if is_diag else "normal",
                        color=_text_color(cmap(n_mat[i, j])),
                    )
                    if is_diag:
                        rect = patches.Rectangle(
                            (j - 0.47, i - 0.47), 0.94, 0.94,
                            linewidth=0.85, edgecolor="#0f172a", facecolor="none", zorder=5,
                        )
                        ax.add_patch(rect)

            for x in np.arange(0.5, 5.5, 1.0):
                ax.axvline(x, color="white", linewidth=0.5, alpha=0.65)
                ax.axhline(x, color="white", linewidth=0.5, alpha=0.65)

            if col == 0:
                ax.set_yticks(np.arange(6))
                ax.set_yticklabels(short_stages, fontsize=5.8, fontweight="bold", color="#0f172a")
                ax.tick_params(axis="y", length=2.2, pad=2.0)
            else:
                ax.set_yticks([])

            if r_idx == 2:
                ax.set_xticks(np.arange(6))
                ax.set_xticklabels(short_tasks, fontsize=5.1, fontweight="bold", color="#0f172a")
                ax.tick_params(axis="x", length=2.2, pad=2.0)
            else:
                ax.set_xticks([])

    # Row group labels on the far left (bold-italic seq + bold Full/LoRA, close to y-tick labels)
    for ax_ref, label in [(ax_full_0, r"$\boldsymbol{seq}$Full"), (ax_lora_0, r"$\boldsymbol{seq}$LoRA")]:
        pos = ax_ref.get_position()
        ymid = 0.5 * (pos.y0 + pos.y1)
        fig.text(
            0.018, ymid, label,
            rotation=90, ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#0f172a",
        )

    # Bottom centered x-axis title
    x_center = 0.5 * (ax_full_0.get_position().x0 + fig.axes[-1].get_position().x1)
    fig.text(x_center, 0.018, "Evaluated Task", ha="center", fontsize=7.2, fontweight="bold", color="#334155")

    # Shared colorbar on the far right (0% - 100%, no text label)
    ax_cbar = fig.add_subplot(gs[:, 4])
    cbar = fig.colorbar(last_im, cax=ax_cbar)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=6.2, colors="#334155", length=2.2, pad=2.0)

    fig.patch.set_facecolor("white")
    if out_pdf is None:
        out_pdf = FIGURES / "stage_heatmap_appendix_2x4.pdf"
    fig.savefig(out_pdf, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


def plot_single_1col(prefix="llama3b", title=r"Llama3B ($\boldsymbol{Seq}$Full)",
                     out_pdf: Path = None, extra_png: Path = None):
    """ICML single-column (3.25 in) figure: detached Base strip + 6x6 SeqFull heatmap,
    per-column peak normalized across {Base, SeqFull}."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    base_row, mat = load_base_and_matrix(prefix, "cl_cosine")
    col_max = np.maximum(
        np.vstack([base_row[None, :], mat]).max(axis=0, keepdims=True),
        1e-6,
    )
    n_base = base_row[None, :] / col_max
    n_mat = mat / col_max

    cmap = _soft_coolwarm()
    short_stages = ["T1 Safety", "T2 Math", "T3 Func.", "T4 Trans.", "T5 Plan", "T6 Code"]
    task_labels = ["Safety", "Math", "Func.", "Trans.", "Plan", "Code"]

    fig = plt.figure(figsize=(3.25, 2.48))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.0, 6.0],
        width_ratios=[1.0, 0.055],
        hspace=0.14,
        wspace=0.055,
        left=0.205, right=0.875, top=0.905, bottom=0.165,
    )
    ax_b = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax_cbar = fig.add_subplot(gs[:, 1])

    # ---- Top detached Base row ----
    ax_b.imshow(n_base, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for j in range(6):
        ax_b.text(
            j, 0, f"{base_row[j]:.1f}",
            ha="center", va="center", fontsize=6.5, fontweight="semibold",
            color="#000000",
        )
    for x in np.arange(0.5, 5.5, 1.0):
        ax_b.axvline(x, color="white", linewidth=0.65, alpha=0.70)
    ax_b.set_xticks([])
    ax_b.set_yticks([0])
    ax_b.set_yticklabels(["Base"], fontsize=6.8, fontweight="bold", color="#0f172a")
    ax_b.tick_params(axis="y", length=2.4, pad=2.4)
    if title:
        ax_b.set_title(title, fontsize=8.2, fontweight="bold", color="#0f172a", pad=5.5)

    # ---- Main 6x6 SeqFull heatmap ----
    im = ax.imshow(n_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(6):
        for j in range(6):
            is_diag = (i == j)
            ax.text(
                j, i, f"{mat[i, j]:.1f}",
                ha="center", va="center",
                fontsize=6.5,
                fontweight="bold" if is_diag else "normal",
                color="#000000",
            )
            if is_diag:
                rect = patches.Rectangle(
                    (j - 0.47, i - 0.47), 0.94, 0.94,
                    linewidth=1.0, edgecolor="#0f172a", facecolor="none", zorder=5,
                )
                ax.add_patch(rect)

    for x in np.arange(0.5, 5.5, 1.0):
        ax.axvline(x, color="white", linewidth=0.65, alpha=0.70)
        ax.axhline(x, color="white", linewidth=0.65, alpha=0.70)

    ax.set_yticks(np.arange(6))
    ax.set_yticklabels(short_stages, fontsize=6.6, fontweight="bold", color="#0f172a")
    ax.tick_params(axis="y", length=2.4, pad=2.4)

    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(task_labels, fontsize=6.5, fontweight="bold", color="#0f172a")
    ax.tick_params(axis="x", length=2.4, pad=2.4)
    ax.set_xlabel("Evaluated Task", fontsize=7.2, fontweight="bold", color="#334155", labelpad=4.0)

    # ---- Colorbar ----
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=6.3, colors="#334155", length=2.4, pad=2.2)

    fig.patch.set_facecolor("white")
    if out_pdf is None:
        out_pdf = FIGURES / f"stage_heatmap_{prefix}_1col.pdf"
    fig.savefig(out_pdf, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    plot_heatmap("llama1b", "Llama1B (seqFull)", mode="global")
    plot_heatmap("llama1b", "Llama1B (seqFull)", mode="colnorm")
    plot_appendix_2x4()
    plot_single_1col(
        "llama3b",
        title=r"Llama3B ($\boldsymbol{Seq}$Full)",
        out_pdf=FIGURES / "stage_heatmap_llama3b_1col.pdf",
    )
