"""Stage-wise 4x4 Appendix heatmaps for Replay across ratios p in {0%, 0.01%, 0.1%, 1%} on all 4 models.

Matches the exact visual style of stage_heatmap_appendix_2x4.pdf and plot_lora_rank_stage_heatmaps.py (ICML 6.75 in):
  - Top detached Base strip (1 x 6) per model column
  - Four 6 x 6 stage matrices per model column for p = 0%, 0.01%, 0.1%, 1%
  - Shared per-(model, task) column normalization across {Base, seqFull p=0..1%, seqLoRA p=0..1%}
    so colors are directly comparable across ratios and between seqFull vs. seqLoRA figures.

Outputs (next to this script):
  - stage_heatmap_replay_full.pdf
  - stage_heatmap_replay_lora.pdf

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_replay_stage_heatmaps.py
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
RATIOS = [
    ("0%", None),
    ("0.01%", "0.0001"),
    ("0.1%", "0.001"),
    ("1%", "0.01"),
]

MODELS = [
    ("llama1b", "Llama1B"),
    ("llama3b", "Llama3B"),
    ("qwen1.7b", "Qwen1.7B"),
    ("qwen4b", "Qwen4B"),
]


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


def load_matrix(run_dir: Path) -> np.ndarray:
    return np.array([[task_score(run_dir / st, t) for t in ORDER] for st in STAGES], dtype=float)


def resolve_replay_run(prefix: str, variant: str, tag: str | None) -> Path:
    if variant == "full":
        pat = f"{OUT}/cl_cosine/{prefix}_*" if tag is None else f"{OUT}/cl_replay/{prefix}_replay{tag}_*"
    elif variant == "lora":
        pat = (
            f"{OUT}/cl_shared_lora_cosine/{prefix}_*"
            if tag is None
            else f"{OUT}/cl_lora_replay/{prefix}_lora_replay{tag}_*"
        )
    else:
        raise ValueError(variant)
    return latest_dir(pat)


def load_all_model_data(prefix: str):
    prefix_, _, sft_f, lora_f = [m for m in dumbbell.MODELS if m[0] == prefix][0]
    bm = dumbbell.load_model(prefix_, sft_f, lora_f)
    tmap = {k: bm["Base"][i] for i, (k, _) in enumerate(dumbbell.TASKS)}
    base_row = np.array([tmap[t] for t in ORDER], dtype=float)

    full_mats = {lab: load_matrix(resolve_replay_run(prefix, "full", tag)) for lab, tag in RATIOS}
    lora_mats = {lab: load_matrix(resolve_replay_run(prefix, "lora", tag)) for lab, tag in RATIOS}

    stack = np.vstack(
        [base_row[None, :]]
        + [full_mats[lab] for lab, _ in RATIOS]
        + [lora_mats[lab] for lab, _ in RATIOS]
    )
    col_max = np.maximum(stack.max(axis=0, keepdims=True), 1e-6)
    return base_row, full_mats, lora_mats, col_max


def plot_variant_4x4(
    all_data: dict,
    variant: str,
    label_prefix: str,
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
    fig = plt.figure(figsize=(6.75, 6.85))
    gs = gridspec.GridSpec(
        1 + len(RATIOS),
        5,
        height_ratios=[1.0] + [6.0] * len(RATIOS),
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.10],
        hspace=0.15,
        wspace=0.072,
        left=0.118,
        right=0.936,
        top=0.955,
        bottom=0.062,
    )

    last_im = None
    row_ax0 = {}
    right_col_ax = None

    for col, (prefix, m_title) in enumerate(MODELS):
        base_row, full_mats, lora_mats, col_max = all_data[prefix]
        mats_by_p = full_mats if variant == "full" else lora_mats
        n_base = base_row[None, :] / col_max

        # ---- Row 0: Detached Base strip ----
        ax_b = fig.add_subplot(gs[0, col])
        ax_b.imshow(n_base, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for j in range(6):
            ax_b.text(
                j, 0, f"{base_row[j]:.1f}",
                ha="center", va="center", fontsize=4.9, fontweight="semibold", color="#000000",
            )
        for x in np.arange(0.5, 5.5, 1.0):
            ax_b.axvline(x, color="white", linewidth=0.5, alpha=0.65)
        ax_b.set_xticks([])
        ax_b.set_title(m_title, fontsize=7.6, fontweight="bold", color="#0f172a", pad=4.2)
        if col == 0:
            ax_b.set_yticks([0])
            ax_b.set_yticklabels(["Base"], fontsize=6.3, fontweight="bold", color="#0f172a")
            ax_b.tick_params(axis="y", length=2.2, pad=2.0)
        else:
            ax_b.set_yticks([])

        # ---- Rows 1..4: p in {0%, 0.01%, 0.1%, 1%} ----
        for r_idx, (lab, _) in enumerate(RATIOS, start=1):
            mat = mats_by_p[lab]
            n_mat = mat / col_max
            ax = fig.add_subplot(gs[r_idx, col])
            if col == 0:
                row_ax0[lab] = ax
            if col == 3 and r_idx == 1:
                right_col_ax = ax

            im = ax.imshow(n_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
            last_im = im
            for i in range(6):
                for j in range(6):
                    is_diag = (i == j)
                    ax.text(
                        j, i, f"{mat[i, j]:.1f}",
                        ha="center", va="center",
                        fontsize=4.8,
                        fontweight="bold" if is_diag else "normal",
                        color="#000000",
                    )
                    if is_diag:
                        rect = patches.Rectangle(
                            (j - 0.47, i - 0.47), 0.94, 0.94,
                            linewidth=0.84, edgecolor="#0f172a", facecolor="none", zorder=5,
                        )
                        ax.add_patch(rect)

            for x in np.arange(0.5, 5.5, 1.0):
                ax.axvline(x, color="white", linewidth=0.5, alpha=0.65)
                ax.axhline(x, color="white", linewidth=0.5, alpha=0.65)

            if col == 0:
                ax.set_yticks(np.arange(6))
                ax.set_yticklabels(SHORT_STAGES, fontsize=5.7, fontweight="bold", color="#0f172a")
                ax.tick_params(axis="y", length=2.2, pad=2.0)
            else:
                ax.set_yticks([])

            if r_idx == len(RATIOS):
                ax.set_xticks(np.arange(6))
                ax.set_xticklabels(SHORT_TASKS, fontsize=5.1, fontweight="bold", color="#0f172a")
                ax.tick_params(axis="x", length=2.2, pad=2.0)
            else:
                ax.set_xticks([])

    for lab, _ in RATIOS:
        pos = row_ax0[lab].get_position()
        ymid = 0.5 * (pos.y0 + pos.y1)
        fig.text(
            0.019,
            ymid,
            f"{label_prefix} ($p={lab[:-1]}$%)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.1,
            fontweight="bold",
            color="#0f172a",
        )

    x_center = 0.5 * (row_ax0[RATIOS[0][0]].get_position().x0 + right_col_ax.get_position().x1)
    fig.text(x_center, 0.014, "Evaluated Task", ha="center", fontsize=7.2, fontweight="bold", color="#334155")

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
    all_data = {prefix: load_all_model_data(prefix) for prefix, _ in MODELS}
    plot_variant_4x4(
        all_data,
        variant="full",
        label_prefix=r"$\boldsymbol{seq}$Full",
        out_pdf=FIGURES / "stage_heatmap_replay_full.pdf",
        extra_png=ARTIFACT_DIR / "stage_heatmap_replay_full_v1.png",
    )
    plot_variant_4x4(
        all_data,
        variant="lora",
        label_prefix=r"$\boldsymbol{seq}$LoRA",
        out_pdf=FIGURES / "stage_heatmap_replay_lora.pdf",
        extra_png=ARTIFACT_DIR / "stage_heatmap_replay_lora_v1.png",
    )


if __name__ == "__main__":
    main()
