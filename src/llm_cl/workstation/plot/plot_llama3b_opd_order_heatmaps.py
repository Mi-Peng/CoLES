"""Stage-wise Appendix heatmaps on Llama-3B (10k/stage) for OPD and Task Order ablation.

Matches the exact visual language of stage_heatmap_ewc_llama3b.pdf / stage_heatmap_olora_llama3b.pdf
(ICML full-width = 6.75 in):
  1. stage_heatmap_opd_llama3b.pdf   (1x4: SeqFull, OPD lambda_SFT=0, 0.1, 1.0)
  2. stage_heatmap_order_llama3b.pdf (1x3: Default Order, FC & Plan First, FC & Plan Last;
                                      each panel shows its own stage sequence on y-axis and
                                      black border on the task trained at each stage)

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_llama3b_opd_order_heatmaps.py
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")
ARTIFACT_DIR = FIGURES

_spec = importlib.util.spec_from_file_location("dumbbell", HERE / "plot_sft_dumbbell.py")
dumbbell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dumbbell)

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
SHORT_TASKS = ["Saf", "Math", "Func", "Tran", "Plan", "Code"]
TASK_STAGE_NAME = {
    "safety": "Safety",
    "math": "Math",
    "function_call": "Func.",
    "translation": "Trans.",
    "planning": "Plan",
    "code": "Code",
}


def _soft_coolwarm():
    base = plt.get_cmap("coolwarm")
    return LinearSegmentedColormap.from_list("soft_coolwarm", base(np.linspace(0.08, 0.90, 256)))


def task_score(stage_dir: Path, task: str) -> float:
    metrics = dumbbell.READERS[task](stage_dir)
    comb = dumbbell.COMBINE.get(task)
    return float(comb(*metrics)) if comb else float(np.mean(metrics))


def load_run_matrix(run_dir: Path):
    """Returns (mat [6x6], trained_task_indices [6], y_labels [6]) in actual training stage order."""
    stage_dirs = [p for p in sorted(run_dir.glob("0*")) if p.is_dir() and "." not in p.name]
    assert len(stage_dirs) == 6, f"Expected 6 stages in {run_dir}, got {len(stage_dirs)}"
    rows = []
    trained_cols = []
    y_labels = []
    for idx, sd in enumerate(stage_dirs):
        trained_task = sd.name.split("_", 1)[1]
        trained_cols.append(ORDER.index(trained_task))
        y_labels.append(f"T{idx + 1} {TASK_STAGE_NAME[trained_task]}")
        rows.append([task_score(sd, t) for t in ORDER])
    return np.array(rows, dtype=float), trained_cols, y_labels


def load_llama3b_base() -> np.ndarray:
    d = OUT / "pretrain" / "llama3b"
    return np.array([task_score(d, t) for t in ORDER], dtype=float)


def plot_strip(
    base_row: np.ndarray,
    col_titles: list[str],
    run_items: list,  # [(mat, trained_cols, y_labels), ...]
    row_label: str,
    per_panel_ylabels: bool,
    out_pdf: Path,
    out_png: Path,
):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.70,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    ncols = len(run_items)
    all_mats = [m for m, _, _ in run_items]
    col_max = np.maximum(base_row, np.max([m.max(axis=0) for m in all_mats], axis=0))
    col_max = np.maximum(col_max, 1e-6)
    n_base = base_row[None, :] / col_max

    cmap = _soft_coolwarm()
    fig = plt.figure(figsize=(6.75, 2.52 if ncols == 4 else 2.62))
    gs = gridspec.GridSpec(
        2, ncols + 1,
        height_ratios=[1.0, 6.0],
        width_ratios=[1.0] * ncols + [0.095 if ncols == 4 else 0.08],
        hspace=0.14,
        wspace=0.56 if per_panel_ylabels else 0.075,
        left=0.098 if per_panel_ylabels else 0.118,
        right=0.930,
        top=0.885,
        bottom=0.155,
    )

    last_im = None
    ax_0 = None
    right_ax = None

    for col in range(ncols):
        mat, trained_cols, y_labels = run_items[col]

        ax_b = fig.add_subplot(gs[0, col])
        ax_b.imshow(n_base, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for j in range(6):
            ax_b.text(
                j, 0, f"{base_row[j]:.1f}",
                ha="center", va="center",
                fontsize=5.0 if ncols == 4 else 5.4,
                fontweight="semibold", color="#000000",
            )
        for x in np.arange(0.5, 5.5, 1.0):
            ax_b.axvline(x, color="white", linewidth=0.5, alpha=0.65)
        ax_b.set_title(col_titles[col], fontsize=7.2, fontweight="bold", color="#0f172a", pad=4.5)
        ax_b.set_xticks([])
        if col == 0 or per_panel_ylabels:
            ax_b.set_yticks([0])
            ax_b.set_yticklabels(["Base"], fontsize=6.0, fontweight="bold", color="#0f172a")
            ax_b.tick_params(axis="y", length=2.0, pad=2.0)
        else:
            ax_b.set_yticks([])

        n_mat = mat / col_max
        ax = fig.add_subplot(gs[1, col])
        if col == 0:
            ax_0 = ax
        if col == ncols - 1:
            right_ax = ax

        im = ax.imshow(n_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        last_im = im
        for i in range(6):
            for j in range(6):
                is_trained = (j == trained_cols[i])
                ax.text(
                    j, i, f"{mat[i, j]:.1f}",
                    ha="center", va="center",
                    fontsize=4.9 if ncols == 4 else 5.3,
                    fontweight="bold" if is_trained else "normal",
                    color="#000000",
                )
                if is_trained:
                    rect = patches.Rectangle(
                        (j - 0.47, i - 0.47), 0.94, 0.94,
                        linewidth=0.90, edgecolor="#0f172a", facecolor="none", zorder=5,
                    )
                    ax.add_patch(rect)

        for x in np.arange(0.5, 5.5, 1.0):
            ax.axvline(x, color="white", linewidth=0.5, alpha=0.65)
            ax.axhline(x, color="white", linewidth=0.5, alpha=0.65)

        if col == 0 or per_panel_ylabels:
            ax.set_yticks(np.arange(6))
            ax.set_yticklabels(y_labels, fontsize=5.6, fontweight="bold", color="#0f172a")
            ax.tick_params(axis="y", length=2.0, pad=1.8)
        else:
            ax.set_yticks([])

        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(SHORT_TASKS, fontsize=5.2 if ncols == 4 else 5.6, fontweight="bold", color="#0f172a")
        ax.tick_params(axis="x", length=2.0, pad=2.0)

    if row_label:
        pos = ax_0.get_position()
        ymid = 0.5 * (pos.y0 + pos.y1)
        fig.text(
            0.018, ymid, row_label,
            rotation=90, ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="#0f172a",
        )

    x_center = 0.5 * (ax_0.get_position().x0 + right_ax.get_position().x1)
    fig.text(x_center, 0.025, "Evaluated Task", ha="center", fontsize=7.2, fontweight="bold", color="#334155")

    ax_cbar = fig.add_subplot(gs[:, ncols])
    cbar = fig.colorbar(last_im, cax=ax_cbar)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=6.0, colors="#334155", length=2.0, pad=2.0)

    fig.patch.set_facecolor("white")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved PDF: {out_pdf}")
    print(f"Saved PNG: {out_png}")


def main():
    base_row = load_llama3b_base()
    sub = OUT / "sub10k"
    run_seqfull = sub / "cl_cosine" / "llama3b_2026-12-10_21-55-07"

    # 1. OPD seqFull (1x4)
    opd_runs = [
        run_seqfull,
        sub / "cl_opd_cosine" / "llama3b_opd_2026-12-10_21-55-07",
        sub / "cl_opd_cosine" / "llama3b_opd_sftw0.1_2026-12-11_13-26-30",
        sub / "cl_opd_cosine" / "llama3b_opd_sftw1_2026-12-11_13-26-30",
    ]
    opd_titles = [
        "SeqFull",
        r"OPD ($\lambda_{\mathrm{SFT}}=0$)",
        r"OPD ($\lambda_{\mathrm{SFT}}=0.1$)",
        r"OPD ($\lambda_{\mathrm{SFT}}=1.0$)",
    ]
    plot_strip(
        base_row=base_row,
        col_titles=opd_titles,
        run_items=[load_run_matrix(r) for r in opd_runs],
        row_label="Llama-3B (10k)",
        per_panel_ylabels=False,
        out_pdf=FIGURES / "stage_heatmap_opd_llama3b.pdf",
        out_png=ARTIFACT_DIR / "stage_heatmap_opd_llama3b_v1.png",
    )

    # 2. Task Order seqFull (1x3)
    order_runs = [
        run_seqfull,
        sub / "cl_cosine_order" / "llama3b_fmt_first_2026-12-11_22-29-58",
        sub / "cl_cosine_order" / "llama3b_fmt_last_2026-12-11_22-30-02",
    ]
    order_titles = [
        "Default Order",
        "FC & Plan First",
        "FC & Plan Last",
    ]
    plot_strip(
        base_row=base_row,
        col_titles=order_titles,
        run_items=[load_run_matrix(r) for r in order_runs],
        row_label="",
        per_panel_ylabels=True,
        out_pdf=FIGURES / "stage_heatmap_order_llama3b.pdf",
        out_png=ARTIFACT_DIR / "stage_heatmap_order_llama3b_v2.png",
    )


if __name__ == "__main__":
    main()
