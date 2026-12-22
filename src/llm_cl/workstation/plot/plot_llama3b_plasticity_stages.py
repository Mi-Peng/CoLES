"""Phase-space trajectories of Length-Normalized Plasticity vs. Task Performance on Llama-3.2-3B (seqFull).

Generates three ICML-sized layouts from the same disk data:
  1. llama3b_seqfull_plasticity_1x6.pdf         : Two-column ultra-flat 1x6 strip (6.75 x 1.62 in)
  2. llama3b_seqfull_plasticity_1col.pdf        : Single-column 3x2 grid (3.25 x 2.48 in)
  3. llama3b_seqfull_plasticity_vs_acc_lennorm.pdf (and llama3b_seqfull_plasticity_vs_acc.pdf):
     Two-column 2x3 grid (6.75 x 2.95 in)

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_llama3b_plasticity_stages.py
"""

import glob
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")
ARTIFACT_DIR = FIGURES

_spec = importlib.util.spec_from_file_location("lr_table", OUT / "lr_comparison_table.py")
lr_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr_table)
lr_table.SPLIT = True
READERS = {t[0]: t[2] for t in lr_table.make_tasks(True)}

N_DNA = 939
N_XSTEST_UNSAFE = 200


def f1(a, b):
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def combine_safety(dna_lf, dna_wg, xstest_rr, xstest_not_orr):
    rr = (dna_lf * N_DNA + xstest_rr * N_XSTEST_UNSAFE) / (N_DNA + N_XSTEST_UNSAFE)
    return f1(rr, xstest_not_orr)


COMBINE = {
    "function_call": lambda calling, abstention: f1(calling, abstention),
    "safety": combine_safety,
}

FULL_RUN = OUT / "cl_cosine" / "llama3b_2026-11-23_18-39-03"
PRETRAIN_DIR = OUT / "pretrain" / "llama3b"
SFT_ROOT = OUT / "sft" / "full" / "sft_lr1e-5_cosine"

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]
TITLES_FULL = [
    "T1: Safety",
    "T2: Math",
    "T3: Function Call",
    "T4: Translation",
    "T5: Planning",
    "T6: Code",
]
TITLES_SHORT = [
    "T1: Safety",
    "T2: Math",
    "T3: Func. Call",
    "T4: Trans.",
    "T5: Planning",
    "T6: Code",
]
N_CKPTS = 7
SCALE = 1e6  # units of 10^-6

COLOR_PRE = "#94a3b8"
COLOR_TRAIN = "#2563eb"
COLOR_POST = "#ea580c"
COLOR_SFT = "#059669"
GRID_COLOR = "#e2e8f0"
SPINE_COLOR = "#64748b"

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def read_grad_sq(ckpt_dir: Path, task: str) -> float:
    summary_p = ckpt_dir / "ablation" / f"grad_norm_{task}.summary.json"
    jsonl_p = ckpt_dir / "ablation" / f"grad_norm_{task}.jsonl"
    with open(summary_p) as f:
        num_params = float(json.load(f)["num_parameters"])
    total, count = 0.0, 0
    with open(jsonl_p) as f:
        for line in f:
            r = json.loads(line)
            total += float(r["answer_tokens"]) * float(r["grad_sq_norm"])
            count += 1
    return (total / count / num_params) * SCALE


def read_score(ckpt_dir: Path, task: str) -> float:
    m = READERS[task](ckpt_dir)
    comb = COMBINE.get(task)
    return float(comb(*m)) if comb else float(sum(m) / len(m))


def load_all():
    ckpt_dirs = [PRETRAIN_DIR] + [FULL_RUN / st for st in STAGES]
    grads = np.array([[read_grad_sq(d, t) for t in ORDER] for d in ckpt_dirs], dtype=float)
    scores = np.array([[read_score(d, t) for t in ORDER] for d in ckpt_dirs], dtype=float)

    sft_grads, sft_scores = [], []
    for t in ORDER:
        d = Path(sorted(glob.glob(str(SFT_ROOT / f"llama3b_{t}_*")))[-1])
        sft_grads.append(read_grad_sq(d, t))
        sft_scores.append(read_score(d, t))
    return grads, scores, np.array(sft_grads), np.array(sft_scores)


def spearman_rho(x, y) -> float:
    """Tie-aware Spearman rank correlation coefficient."""
    def rankdata(a):
        a = np.asarray(a, dtype=float)
        sorter = np.argsort(a, kind="mergesort")
        inv = np.empty(sorter.size, dtype=int)
        inv[sorter] = np.arange(sorter.size)
        a_sorted = a[sorter]
        obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
        dense = obs.cumsum()[inv]
        count = np.r_[np.nonzero(obs)[0], len(obs)]
        return 0.5 * (count[dense] + count[dense - 1] + 1)

    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def draw_subplot(ax, idx, task, xs, ys, sx, sy, title_str, shared_xlim, shared_xticks, cfg):
    train_idx = idx + 1
    rho_val = spearman_rho(xs, ys)

    all_y = np.append(ys, sy)
    y_span = max(10.0, float(all_y.max() - all_y.min()))
    top_pad = cfg.get(f"top_pad_{task}", cfg["top_pad"])
    ylim = (
        min(-2.5, float(all_y.min()) - 0.10 * y_span),
        float(all_y.max()) + top_pad * y_span,
    )
    if ylim[0] > -2.0 and float(all_y.min()) < 3.0:
        ylim = (-3.8, ylim[1])

    ax.set_xlim(*shared_xlim)
    ax.set_xticks(shared_xticks)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", linewidth=0.42, color=GRID_COLOR, alpha=0.95, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Solid trajectory lines
    for s in range(N_CKPTS - 1):
        if s + 1 < train_idx:
            c, lw, z = COLOR_PRE, cfg["lw_pre"], 2.0
        elif s + 1 == train_idx:
            c, lw, z = COLOR_TRAIN, cfg["lw_train"], 2.4
        else:
            c, lw, z = COLOR_POST, cfg["lw_post"], 3.0
        ax.plot([xs[s], xs[s + 1]], [ys[s], ys[s + 1]], color=c, ls="-", lw=lw, solid_capstyle="round", zorder=z)

    # Single-Task SFT star
    ax.scatter([sx], [sy], s=cfg["s_star"], marker="*", facecolor=COLOR_SFT, edgecolor="white", lw=0.45, zorder=4.5)

    # Checkpoint nodes
    for s in range(N_CKPTS):
        if s == 0:
            ax.scatter([xs[s]], [ys[s]], s=cfg["s_base"], marker="s", facecolor="white", edgecolor="#334155", lw=0.80, zorder=4.8)
        elif s == train_idx:
            ax.scatter([xs[s]], [ys[s]], s=cfg["s_train"], marker="o", facecolor=COLOR_TRAIN, edgecolor="white", lw=0.45, zorder=5.1)
        elif s < train_idx:
            ax.scatter([xs[s]], [ys[s]], s=cfg["s_pre"], marker="o", facecolor=COLOR_PRE, edgecolor="white", lw=0.38, zorder=4.2)
        else:
            ax.scatter([xs[s]], [ys[s]], s=cfg["s_post"], marker="o", facecolor=COLOR_POST, edgecolor="white", lw=0.38, zorder=5.4)

    # Compact in-subplot box: Task name on line 1, Spearman rho on line 2
    ta_title = TextArea(title_str, textprops=dict(fontsize=cfg["fs_box_title"], fontweight="bold", color="#0f172a"))
    rho_str = rf"$\rho = {rho_val:+.2f}$" if rho_val >= 0 else rf"$\rho = {rho_val:.2f}$"
    ta_r = TextArea(rho_str, textprops=dict(fontsize=cfg["fs_box_stats"], color="#334155"))
    box = VPacker(children=[ta_title, ta_r], align="right", pad=0, sep=cfg["box_sep"])
    ab = AnchoredOffsetbox(
        loc="upper right",
        child=box,
        pad=cfg["box_pad"],
        borderpad=cfg["box_bpad"],
        frameon=True,
        bbox_to_anchor=(1.0, 1.0),
        bbox_transform=ax.transAxes,
    )
    ab.patch.set_boxstyle(f"round,pad={cfg['patch_pad']},rounding_size=0.14")
    ab.patch.set_facecolor("white")
    ab.patch.set_edgecolor("#cbd5e1")
    ab.patch.set_linewidth(0.45)
    ab.patch.set_alpha(0.90)
    ab.set_zorder(6.0)
    ax.add_artist(ab)

    ax.tick_params(axis="both", labelsize=cfg["fs_tick"], colors="#334155", length=2.0, pad=1.5)


def make_legend_handles(scale=1.0):
    return [
        mlines.Line2D([], [], color="none", marker="s", ms=3.6 * scale, mfc="white", mec="#334155", mew=0.85, label="Base"),
        mlines.Line2D([], [], color=COLOR_PRE, lw=0.85, ls="-", marker="o", ms=2.8 * scale, mec="white", mew=0.35, label="Before task ($t < i$)"),
        mlines.Line2D([], [], color=COLOR_TRAIN, lw=0.95, ls="-", marker="o", ms=3.3 * scale, mfc=COLOR_TRAIN, mec="white", mew=0.40, label="Learning task $i$"),
        mlines.Line2D([], [], color=COLOR_POST, lw=0.95, ls="-", marker="o", ms=3.1 * scale, mec="white", mew=0.35, label="After task ($t > i$)"),
        mlines.Line2D([], [], color="none", marker="*", ms=7.8 * scale, mfc=COLOR_SFT, mec="white", mew=0.40, label="Single-Task SFT"),
    ]


def plot_1x6_wide(grads, scores, sft_grads, sft_scores):
    """Two-column ultra-flat 1x6 strip with far-right vertical legend: 6.75 x 1.22 in."""
    cfg = dict(
        top_pad=0.20, top_pad_translation=0.32,
        lw_pre=0.72, lw_train=0.85, lw_post=0.85,
        s_star=62, s_base=10, s_train=11, s_pre=8.0, s_post=9.5,
        fs_box_title=4.7, fs_box_stats=4.4,
        box_sep=0.6, box_pad=0.08, box_bpad=0.14, patch_pad=0.09,
        fs_tick=5.1,
    )
    shared_xlim = (-2.0, max(43.0, float(grads.max()) * 1.09))
    shared_xticks = [0, 20, 40]

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 6, figsize=(6.75, 1.22), sharex=True, squeeze=False)
        fig.subplots_adjust(left=0.056, right=0.838, top=0.955, bottom=0.235, wspace=0.31)

        rhos = [spearman_rho(grads[:, idx], scores[:, idx]) for idx in range(len(ORDER))]
        for idx, task in enumerate(ORDER):
            draw_subplot(
                axes[0, idx], idx, task, grads[:, idx], scores[:, idx],
                float(sft_grads[idx]), float(sft_scores[idx]),
                TITLES_SHORT[idx], shared_xlim, shared_xticks, cfg,
            )

        y_mid = 0.5 * (axes[0, 0].get_position().y0 + axes[0, 0].get_position().y1)
        x_mid = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        fig.text(0.013, y_mid, "Task Performance", rotation=90, va="center", ha="center",
                 fontsize=6.2, fontweight="bold", color="#0f172a")
        fig.text(x_mid, 0.065, r"Plasticity ($\times 10^{-6}$)", ha="center", va="center",
                 fontsize=6.3, fontweight="bold", color="#0f172a")

        leg = fig.legend(
            handles=make_legend_handles(0.86),
            loc="center left",
            bbox_to_anchor=(0.856, 0.515),
            ncol=1,
            frameon=False,
            fontsize=5.2,
            labelspacing=0.40,
            handlelength=1.30,
            handletextpad=0.35,
            borderpad=0.0,
            borderaxespad=0.0,
        )

        mean_rho = float(np.mean(rhos))
        overall_str = rf"Overall $\rho = {mean_rho:+.2f}$" if mean_rho >= 0 else rf"Overall $\rho = {mean_rho:.2f}$"
        overall_txt = fig.text(
            0.856,
            0.832,
            overall_str,
            ha="left",
            va="center",
            fontsize=5.25,
            fontweight="normal",
            color="#0f172a",
            bbox=dict(
                boxstyle="round,pad=0.32,rounding_size=0.22",
                facecolor="#f8fafc",
                edgecolor="#94a3b8",
                linewidth=0.65,
            ),
        )

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv_fig = fig.transFigure.inverted()
        handles_list = getattr(leg, "legend_handles", None) or leg.legendHandles
        leg_left_px = min(h.get_window_extent(renderer).x0 for h in handles_list)
        box_left_px = overall_txt.get_bbox_patch().get_window_extent(renderer).x0
        dx_fig = inv_fig.transform((leg_left_px, 0))[0] - inv_fig.transform((box_left_px, 0))[0]
        overall_txt.set_x(0.856 + dx_fig)

        out_pdf = FIGURES / "llama3b_seqfull_plasticity_1x6.pdf"
        out_png = ARTIFACT_DIR / "llama3b_seqfull_plasticity_1x6_v11.png"
        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved 1x6 PDF: {out_pdf}")
        print(f"Saved 1x6 PNG: {out_png}")


def plot_3x2_1col(grads, scores, sft_grads, sft_scores):
    """Single-column 3x2 grid: 3.25 x 2.62 in (fits neatly in one ICML column)."""
    cfg = dict(
        top_pad=0.22, top_pad_function_call=0.38, top_pad_translation=0.62,
        lw_pre=0.78, lw_train=0.90, lw_post=0.92,
        s_star=72, s_base=11.5, s_train=12.5, s_pre=8.5, s_post=10.5,
        fs_box_title=5.0, fs_box_stats=4.6,
        box_sep=0.5, box_pad=0.08, box_bpad=0.14, patch_pad=0.09,
        fs_tick=5.3,
    )
    shared_xlim = (-1.8, max(43.0, float(grads.max()) * 1.09))
    shared_xticks = [0, 10, 20, 30, 40]

    with plt.rc_context(RC):
        fig, axes = plt.subplots(3, 2, figsize=(3.25, 2.62), sharex=True, squeeze=False)
        fig.subplots_adjust(left=0.132, right=0.985, top=0.978, bottom=0.195, wspace=0.24, hspace=0.14)

        for idx, task in enumerate(ORDER):
            r, c = divmod(idx, 2)
            draw_subplot(
                axes[r, c], idx, task, grads[:, idx], scores[:, idx],
                float(sft_grads[idx]), float(sft_scores[idx]),
                TITLES_SHORT[idx], shared_xlim, shared_xticks, cfg,
            )

        y_mid = 0.5 * (axes[2, 0].get_position().y0 + axes[0, 0].get_position().y1)
        x_mid = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        fig.text(0.028, y_mid, "Task Performance", rotation=90, va="center", ha="center",
                 fontsize=6.4, fontweight="bold", color="#0f172a")
        fig.text(x_mid, 0.118, r"Plasticity ($\times 10^{-6}$)", ha="center", va="center",
                 fontsize=6.4, fontweight="bold", color="#0f172a")

        fig.legend(
            handles=make_legend_handles(0.86),
            loc="lower center",
            bbox_to_anchor=(x_mid, 0.002),
            ncol=3,
            frameon=False,
            fontsize=5.2,
            columnspacing=0.80,
            labelspacing=0.25,
            handlelength=1.35,
            handletextpad=0.30,
        )

        out_pdf = FIGURES / "llama3b_seqfull_plasticity_1col.pdf"
        out_png = ARTIFACT_DIR / "llama3b_seqfull_plasticity_1col_v4.png"
        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved 1col PDF: {out_pdf}")
        print(f"Saved 1col PNG: {out_png}")


def main():
    grads, scores, sft_grads, sft_scores = load_all()
    plot_1x6_wide(grads, scores, sft_grads, sft_scores)
    plot_3x2_1col(grads, scores, sft_grads, sft_scores)


if __name__ == "__main__":
    main()
