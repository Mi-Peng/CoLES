"""Stage-wise Appendix heatmaps on Llama3B for EWC, LwF, and O-LoRA across regularization weights.

Matches the exact visual language of stage_heatmap_appendix_2x4.pdf (ICML full-width = 6.75 in):
  1. stage_heatmap_ewc_llama3b.pdf   (2x4: seqFull + seqLoRA across lambda_EWC in {0, 0.01, 0.1, 1.0})
  2. stage_heatmap_lwf_llama3b.pdf   (2x4: seqFull + seqLoRA across lambda_LwF in {0, 0.2, 0.5, 0.8})
  3. stage_heatmap_olora_llama3b.pdf (1x4: O-LoRA across lambda_O-LoRA in {0, 0.5, 1.0, 2.0})

All three figures share a single per-task column peak across Llama3B runs so colors are directly comparable.

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_llama3b_cl_methods_heatmaps.py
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
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]
SHORT_STAGES = ["T1 Safety", "T2 Math", "T3 Func.", "T4 Trans.", "T5 Plan", "T6 Code"]
SHORT_TASKS = ["Saf", "Math", "Func", "Tran", "Plan", "Code"]


def _soft_coolwarm():
    base = plt.get_cmap("coolwarm")
    return LinearSegmentedColormap.from_list("soft_coolwarm", base(np.linspace(0.08, 0.90, 256)))


def latest_dir(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No directory matched: {pattern}")
    return Path(matches[-1])


def task_score(stage_dir: Path, task: str) -> float:
    metrics = dumbbell.READERS[task](stage_dir)
    comb = dumbbell.COMBINE.get(task)
    return float(comb(*metrics)) if comb else float(np.mean(metrics))


def load_matrix(run_dir: Path, stage1_override: Path = None) -> np.ndarray:
    rows = []
    for i, st in enumerate(STAGES):
        sd = stage1_override if (i == 0 and stage1_override is not None) else (run_dir / st)
        rows.append([task_score(sd, t) for t in ORDER])
    return np.array(rows, dtype=float)


def load_llama3b_base() -> np.ndarray:
    prefix_, _, sft_f, lora_f = [m for m in dumbbell.MODELS if m[0] == "llama3b"][0]
    bm = dumbbell.load_model(prefix_, sft_f, lora_f)
    tmap = {k: bm["Base"][i] for i, (k, _) in enumerate(dumbbell.TASKS)}
    return np.array([tmap[t] for t in ORDER], dtype=float)


def plot_2x4_method(
    base_row: np.ndarray,
    col_titles: list[str],
    full_mats: list[np.ndarray],
    lora_mats: list[np.ndarray],
    col_max: np.ndarray,
    out_pdf: Path,
    extra_png: Path = None,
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

    cmap = _soft_coolwarm()
    fig = plt.figure(figsize=(6.75, 4.18))
    gs = gridspec.GridSpec(
        3, 5,
        height_ratios=[1.0, 6.0, 6.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.11],
        hspace=0.18,
        wspace=0.075,
        left=0.118, right=0.935, top=0.932, bottom=0.095,
    )

    n_base = base_row[None, :] / col_max
    last_im = None
    ax_full_0 = None
    ax_lora_0 = None
    right_ax = None

    for col in range(4):
        ax_b = fig.add_subplot(gs[0, col])
        ax_b.imshow(n_base, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for j in range(6):
            ax_b.text(
                j, 0, f"{base_row[j]:.1f}",
                ha="center", va="center", fontsize=5.0, fontweight="semibold", color="#000000",
            )
        for x in np.arange(0.5, 5.5, 1.0):
            ax_b.axvline(x, color="white", linewidth=0.5, alpha=0.65)
        ax_b.set_xticks([])
        ax_b.set_title(col_titles[col], fontsize=7.4, fontweight="bold", color="#0f172a", pad=4.5)
        if col == 0:
            ax_b.set_yticks([0])
            ax_b.set_yticklabels(["Base"], fontsize=6.4, fontweight="bold", color="#0f172a")
            ax_b.tick_params(axis="y", length=2.2, pad=2.2)
        else:
            ax_b.set_yticks([])

        for r_idx, mat in enumerate([full_mats[col], lora_mats[col]], start=1):
            n_mat = mat / col_max
            ax = fig.add_subplot(gs[r_idx, col])
            if col == 0 and r_idx == 1:
                ax_full_0 = ax
            if col == 0 and r_idx == 2:
                ax_lora_0 = ax
            if col == 3 and r_idx == 1:
                right_ax = ax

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
                        color="#000000",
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
                ax.set_yticklabels(SHORT_STAGES, fontsize=5.8, fontweight="bold", color="#0f172a")
                ax.tick_params(axis="y", length=2.2, pad=2.0)
            else:
                ax.set_yticks([])

            if r_idx == 2:
                ax.set_xticks(np.arange(6))
                ax.set_xticklabels(SHORT_TASKS, fontsize=5.1, fontweight="bold", color="#0f172a")
                ax.tick_params(axis="x", length=2.2, pad=2.0)
            else:
                ax.set_xticks([])

    for ax_ref, label in [(ax_full_0, r"$\boldsymbol{seq}$Full"), (ax_lora_0, r"$\boldsymbol{seq}$LoRA")]:
        pos = ax_ref.get_position()
        ymid = 0.5 * (pos.y0 + pos.y1)
        fig.text(
            0.018, ymid, label,
            rotation=90, ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#0f172a",
        )

    x_center = 0.5 * (ax_full_0.get_position().x0 + right_ax.get_position().x1)
    fig.text(x_center, 0.018, "Evaluated Task", ha="center", fontsize=7.2, fontweight="bold", color="#334155")

    ax_cbar = fig.add_subplot(gs[:, 4])
    cbar = fig.colorbar(last_im, cax=ax_cbar)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=6.2, colors="#334155", length=2.2, pad=2.0)

    fig.patch.set_facecolor("white")
    fig.savefig(out_pdf, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


def plot_1x4_method(
    base_row: np.ndarray,
    col_titles: list[str],
    mats: list[np.ndarray],
    row_label: str,
    col_max: np.ndarray,
    out_pdf: Path,
    extra_png: Path = None,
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

    cmap = _soft_coolwarm()
    fig = plt.figure(figsize=(6.75, 2.52))
    gs = gridspec.GridSpec(
        2, 5,
        height_ratios=[1.0, 6.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.11],
        hspace=0.18,
        wspace=0.075,
        left=0.118, right=0.935, top=0.892, bottom=0.155,
    )

    n_base = base_row[None, :] / col_max
    last_im = None
    ax_0 = None
    right_ax = None

    for col in range(4):
        ax_b = fig.add_subplot(gs[0, col])
        ax_b.imshow(n_base, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for j in range(6):
            ax_b.text(
                j, 0, f"{base_row[j]:.1f}",
                ha="center", va="center", fontsize=5.0, fontweight="semibold", color="#000000",
            )
        for x in np.arange(0.5, 5.5, 1.0):
            ax_b.axvline(x, color="white", linewidth=0.5, alpha=0.65)
        ax_b.set_xticks([])
        ax_b.set_title(col_titles[col], fontsize=7.4, fontweight="bold", color="#0f172a", pad=4.5)
        if col == 0:
            ax_b.set_yticks([0])
            ax_b.set_yticklabels(["Base"], fontsize=6.4, fontweight="bold", color="#0f172a")
            ax_b.tick_params(axis="y", length=2.2, pad=2.2)
        else:
            ax_b.set_yticks([])

        mat = mats[col]
        n_mat = mat / col_max
        ax = fig.add_subplot(gs[1, col])
        if col == 0:
            ax_0 = ax
        if col == 3:
            right_ax = ax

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
                    color="#000000",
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
            ax.set_yticklabels(SHORT_STAGES, fontsize=5.8, fontweight="bold", color="#0f172a")
            ax.tick_params(axis="y", length=2.2, pad=2.0)
        else:
            ax.set_yticks([])

        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(SHORT_TASKS, fontsize=5.1, fontweight="bold", color="#0f172a")
        ax.tick_params(axis="x", length=2.2, pad=2.0)

    pos = ax_0.get_position()
    ymid = 0.5 * (pos.y0 + pos.y1)
    fig.text(
        0.018, ymid, row_label,
        rotation=90, ha="center", va="center",
        fontsize=7.8, fontweight="bold", color="#0f172a",
    )

    x_center = 0.5 * (ax_0.get_position().x0 + right_ax.get_position().x1)
    fig.text(x_center, 0.025, "Evaluated Task", ha="center", fontsize=7.2, fontweight="bold", color="#334155")

    ax_cbar = fig.add_subplot(gs[:, 4])
    cbar = fig.colorbar(last_im, cax=ax_cbar)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=6.2, colors="#334155", length=2.2, pad=2.0)

    fig.patch.set_facecolor("white")
    fig.savefig(out_pdf, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


def main():
    base_row = load_llama3b_base()

    seq_full_dir = latest_dir(f"{OUT}/cl_cosine/llama3b_*")
    seq_lora_dir = latest_dir(f"{OUT}/cl_shared_lora_cosine/llama3b_lora_*")
    merged_lora_dir = latest_dir(f"{OUT}/cl_merged_lora_cosine/llama3b_merged_lora_*")

    mat_seq_full = load_matrix(seq_full_dir)
    mat_seq_lora = load_matrix(seq_lora_dir)
    mat_merged_lora = load_matrix(merged_lora_dir)

    # 1. EWC: lambda in {0, 0.01, 0.1, 1.0} (Stage 1 reuses baseline checkpoint)
    ewc_lams = ["0.01", "0.1", "1"]
    ewc_full = [mat_seq_full] + [
        load_matrix(latest_dir(f"{OUT}/cl_ewc_cosine/llama3b_ewc_lam{l}_*"), seq_full_dir / "01_safety")
        for l in ewc_lams
    ]
    ewc_lora = [mat_seq_lora] + [
        load_matrix(latest_dir(f"{OUT}/cl_lora_ewc_cosine/llama3b_lora_ewc_lam{l}_*"), seq_lora_dir / "01_safety")
        for l in ewc_lams
    ]

    # 2. LwF: lambda in {0, 0.2, 0.5, 0.8}
    lwf_lams = ["0.2", "0.5", "0.8"]
    lwf_full = [mat_seq_full] + [
        load_matrix(latest_dir(f"{OUT}/cl_lwf_cosine/llama3b_lwf_lam{l}_*")) for l in lwf_lams
    ]
    lwf_lora = [mat_seq_lora] + [
        load_matrix(latest_dir(f"{OUT}/cl_lora_lwf_cosine/llama3b_lora_lwf_lam{l}_*")) for l in lwf_lams
    ]

    # 3. O-LoRA: lambda in {0 (Merged LoRA), 0.5, 1.0, 2.0}
    olora_lams = ["0.5", "1", "2"]
    olora_mats = [mat_merged_lora] + [
        load_matrix(latest_dir(f"{OUT}/cl_olora_cosine/llama3b_olora_lam{l}_*")) for l in olora_lams
    ]

    # Unified Llama3B per-task peak across all runs
    all_stack = np.vstack([base_row[None, :]] + ewc_full + ewc_lora + lwf_full + lwf_lora + olora_mats)
    col_max = np.maximum(all_stack.max(axis=0, keepdims=True), 1e-6)

    plot_2x4_method(
        base_row,
        [r"$\lambda_{\mathrm{EWC}} = 0$", r"$\lambda_{\mathrm{EWC}} = 0.01$", r"$\lambda_{\mathrm{EWC}} = 0.1$", r"$\lambda_{\mathrm{EWC}} = 1.0$"],
        ewc_full,
        ewc_lora,
        col_max,
        FIGURES / "stage_heatmap_ewc_llama3b.pdf",
        ARTIFACT_DIR / "stage_heatmap_ewc_llama3b_v1.png",
    )
    plot_2x4_method(
        base_row,
        [r"$\lambda_{\mathrm{LwF}} = 0$", r"$\lambda_{\mathrm{LwF}} = 0.2$", r"$\lambda_{\mathrm{LwF}} = 0.5$", r"$\lambda_{\mathrm{LwF}} = 0.8$"],
        lwf_full,
        lwf_lora,
        col_max,
        FIGURES / "stage_heatmap_lwf_llama3b.pdf",
        ARTIFACT_DIR / "stage_heatmap_lwf_llama3b_v1.png",
    )
    plot_1x4_method(
        base_row,
        [r"$\lambda_{\mathrm{O\!-\!LoRA}} = 0$", r"$\lambda_{\mathrm{O\!-\!LoRA}} = 0.5$", r"$\lambda_{\mathrm{O\!-\!LoRA}} = 1.0$", r"$\lambda_{\mathrm{O\!-\!LoRA}} = 2.0$"],
        olora_mats,
        "O-LoRA",
        col_max,
        FIGURES / "stage_heatmap_olora_llama3b.pdf",
        ARTIFACT_DIR / "stage_heatmap_olora_llama3b_v1.png",
    )


if __name__ == "__main__":
    main()
