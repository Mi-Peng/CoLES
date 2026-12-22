"""Matching 1x6 phase-space plots (6.75 x 1.22 in) for Effective Rank and Dormant Neurons vs. Task Performance.

Matches the exact visual design of llama3b_seqfull_plasticity_1x6.pdf:
  - Same colors, thin solid lines, small nodes, large emerald Single-Task SFT star
  - Same far-right vertical legend (Base, Before task (t < i), Learning task i, After task (t > i), Single-Task SFT)
  - Same compact in-subplot box (Task name + Pearson r), automatically placed on upper-left or
    upper-right to avoid overlapping vertical trajectories
  - Unified x-axis across all 6 tasks in each strip

Outputs:
  - /scratch/pawsey1015/pmi/llm_cl/output/figures/llama3b_seqfull_erank_1x6.pdf
  - /scratch/pawsey1015/pmi/llm_cl/output/figures/llama3b_seqfull_dormant_1x6.pdf
  - Versioned PNG previews in the artifact directory

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_llama3b_rep_plasticity.py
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
TITLES_SHORT = [
    "T1: Safety",
    "T2: Math",
    "T3: Func. Call",
    "T4: Trans.",
    "T5: Planning",
    "T6: Code",
]
N_CKPTS = 7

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


def read_score(ckpt_dir: Path, task: str) -> float:
    m = READERS[task](ckpt_dir)
    comb = COMBINE.get(task)
    return float(comb(*m)) if comb else float(sum(m) / len(m))


def read_erank(ckpt_dir: Path, task: str) -> float:
    p = ckpt_dir / "ablation" / f"rep_plasticity_{task}.summary.json"
    return float(json.load(open(p))["final_norm_raw"]["erank"])


def read_dormant(ckpt_dir: Path, task: str, tau: float = 0.5) -> float:
    p = ckpt_dir / "ablation" / f"rep_plasticity_{task}.npz"
    s_i = np.load(p)["s_i"]
    return float((s_i <= tau).mean() * 100.0)


def load_metric_matrix(reader_fn):
    ckpt_dirs = [PRETRAIN_DIR] + [FULL_RUN / st for st in STAGES]
    xs = np.array([[reader_fn(d, t) for t in ORDER] for d in ckpt_dirs], dtype=float)
    ys = np.array([[read_score(d, t) for t in ORDER] for d in ckpt_dirs], dtype=float)
    sft_x, sft_y = [], []
    for t in ORDER:
        d = Path(sorted(glob.glob(str(SFT_ROOT / f"llama3b_{t}_*")))[-1])
        sft_x.append(reader_fn(d, t))
        sft_y.append(read_score(d, t))
    return xs, ys, np.array(sft_x, dtype=float), np.array(sft_y, dtype=float)


def make_legend_handles(scale=0.86):
    return [
        mlines.Line2D([], [], color="none", marker="s", ms=3.6 * scale, mfc="white", mec="#334155", mew=0.85, label="Base"),
        mlines.Line2D([], [], color=COLOR_PRE, lw=0.85, ls="-", marker="o", ms=2.8 * scale, mec="white", mew=0.35, label="Before task ($t < i$)"),
        mlines.Line2D([], [], color=COLOR_TRAIN, lw=0.95, ls="-", marker="o", ms=3.3 * scale, mfc=COLOR_TRAIN, mec="white", mew=0.40, label="Learning task $i$"),
        mlines.Line2D([], [], color=COLOR_POST, lw=0.95, ls="-", marker="o", ms=3.1 * scale, mec="white", mew=0.35, label="After task ($t > i$)"),
        mlines.Line2D([], [], color="none", marker="*", ms=7.8 * scale, mfc=COLOR_SFT, mec="white", mew=0.40, label="Single-Task SFT"),
    ]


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


def plot_1x6_strip(
    xs_mat,
    ys_mat,
    sft_x,
    sft_y,
    xlim,
    xticks,
    xlabel,
    box_locs,
    out_pdf: Path,
    out_png: Path,
    extra_top_pad_tasks=("function_call",),
):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 6, figsize=(6.75, 1.22), sharex=True, squeeze=False)
        fig.subplots_adjust(left=0.056, right=0.838, top=0.955, bottom=0.235, wspace=0.31)

        rhos = []
        for idx, task in enumerate(ORDER):
            ax = axes[0, idx]
            train_idx = idx + 1
            xs = xs_mat[:, idx]
            ys = ys_mat[:, idx]
            sx, sy = float(sft_x[idx]), float(sft_y[idx])

            rho_val = spearman_rho(xs, ys)
            rhos.append(rho_val)

            all_y = np.append(ys, sy)
            y_span = max(10.0, float(all_y.max() - all_y.min()))
            top_pad = 0.44 if task in extra_top_pad_tasks else 0.22
            ylim = (
                min(-2.5, float(all_y.min()) - 0.10 * y_span),
                float(all_y.max()) + top_pad * y_span,
            )
            if ylim[0] > -2.0 and float(all_y.min()) < 3.0:
                ylim = (-3.8, ylim[1])

            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.set_ylim(*ylim)
            ax.grid(True, linestyle="--", linewidth=0.42, color=GRID_COLOR, alpha=0.95, zorder=0)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            for s in range(N_CKPTS - 1):
                if s + 1 < train_idx:
                    c, lw, z = COLOR_PRE, 0.72, 2.0
                elif s + 1 == train_idx:
                    c, lw, z = COLOR_TRAIN, 0.85, 2.4
                else:
                    c, lw, z = COLOR_POST, 0.85, 3.0
                ax.plot([xs[s], xs[s + 1]], [ys[s], ys[s + 1]], color=c, ls="-", lw=lw, solid_capstyle="round", zorder=z)

            ax.scatter([sx], [sy], s=62, marker="*", facecolor=COLOR_SFT, edgecolor="white", lw=0.45, zorder=4.5)

            for s in range(N_CKPTS):
                if s == 0:
                    ax.scatter([xs[s]], [ys[s]], s=10, marker="s", facecolor="white", edgecolor="#334155", lw=0.80, zorder=4.8)
                elif s == train_idx:
                    ax.scatter([xs[s]], [ys[s]], s=11, marker="o", facecolor=COLOR_TRAIN, edgecolor="white", lw=0.45, zorder=5.1)
                elif s < train_idx:
                    ax.scatter([xs[s]], [ys[s]], s=8.0, marker="o", facecolor=COLOR_PRE, edgecolor="white", lw=0.38, zorder=4.2)
                else:
                    ax.scatter([xs[s]], [ys[s]], s=9.5, marker="o", facecolor=COLOR_POST, edgecolor="white", lw=0.38, zorder=5.4)

            loc = box_locs[idx]
            align = "left" if "left" in loc else "right"
            anchor = {
                "upper left": (0.0, 1.0),
                "upper right": (1.0, 1.0),
                "lower left": (0.0, 0.0),
                "lower right": (1.0, 0.0),
            }[loc]
            ta_title = TextArea(TITLES_SHORT[idx], textprops=dict(fontsize=4.7, fontweight="bold", color="#0f172a"))
            ta_r = TextArea(rf"$\rho = {rho_val:+.2f}$" if rho_val >= 0 else rf"$\rho = {rho_val:.2f}$",
                            textprops=dict(fontsize=4.4, color="#334155"))
            box = VPacker(children=[ta_title, ta_r], align=align, pad=0, sep=0.6)
            ab = AnchoredOffsetbox(
                loc=loc,
                child=box,
                pad=0.08,
                borderpad=0.14,
                frameon=True,
                bbox_to_anchor=anchor,
                bbox_transform=ax.transAxes,
            )
            ab.patch.set_boxstyle("round,pad=0.09,rounding_size=0.14")
            ab.patch.set_facecolor("white")
            ab.patch.set_edgecolor("#cbd5e1")
            ab.patch.set_linewidth(0.45)
            ab.patch.set_alpha(0.90)
            ab.set_zorder(6.0)
            ax.add_artist(ab)

            ax.tick_params(axis="both", labelsize=5.1, colors="#334155", length=2.0, pad=1.5)

        y_mid = 0.5 * (axes[0, 0].get_position().y0 + axes[0, 0].get_position().y1)
        x_mid = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        fig.text(0.013, y_mid, "Task Performance", rotation=90, va="center", ha="center",
                 fontsize=6.2, fontweight="bold", color="#0f172a")
        fig.text(x_mid, 0.065, xlabel, ha="center", va="center",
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

        # Sub-pixel align the left border of the Overall rho box with the leftmost legend handle
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv_fig = fig.transFigure.inverted()
        handles_list = getattr(leg, "legend_handles", None) or leg.legendHandles
        leg_left_px = min(h.get_window_extent(renderer).x0 for h in handles_list)
        box_left_px = overall_txt.get_bbox_patch().get_window_extent(renderer).x0
        dx_fig = inv_fig.transform((leg_left_px, 0))[0] - inv_fig.transform((box_left_px, 0))[0]
        overall_txt.set_x(0.856 + dx_fig)

        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved PDF: {out_pdf}")
        print(f"Saved PNG: {out_png}")


def main():
    # 1. Effective Rank (final_norm_raw)
    er_x, er_y, er_sx, er_sy = load_metric_matrix(read_erank)
    plot_1x6_strip(
        er_x, er_y, er_sx, er_sy,
        xlim=(400, 2750),
        xticks=[500, 1500, 2500],
        xlabel="Effective Rank",
        box_locs=["upper right", "upper left", "upper left", "upper left", "upper right", "upper left"],
        out_pdf=FIGURES / "llama3b_seqfull_erank_1x6.pdf",
        out_png=ARTIFACT_DIR / "llama3b_seqfull_erank_1x6_v9.png",
    )

    # 2. Dormant Neurons (relaxed tau = 0.5, since standard tau <= 0.1 is ~0% everywhere)
    dm_x, dm_y, dm_sx, dm_sy = load_metric_matrix(lambda d, t: read_dormant(d, t, tau=0.5))
    plot_1x6_strip(
        dm_x, dm_y, dm_sx, dm_sy,
        xlim=(-0.8, 18.8),
        xticks=[0, 5, 10, 15],
        xlabel=r"Dormant Neurons ($\tau=0.5$, %)",
        box_locs=["upper left", "upper right", "upper right", "upper right", "upper left", "upper right"],
        out_pdf=FIGURES / "llama3b_seqfull_dormant_1x6.pdf",
        out_png=ARTIFACT_DIR / "llama3b_seqfull_dormant_1x6_v9.png",
    )

    # 3. Dormant Neurons (tau = 1)
    dm1_x, dm1_y, dm1_sx, dm1_sy = load_metric_matrix(lambda d, t: read_dormant(d, t, tau=1.0))
    plot_1x6_strip(
        dm1_x, dm1_y, dm1_sx, dm1_sy,
        xlim=(63.6, 70.4),
        xticks=[64, 66, 68, 70],
        xlabel=r"Dormant Neurons ($\tau=1$, %)",
        box_locs=["upper right", "upper right", "upper left", "upper left", "upper right", "upper left"],
        out_pdf=FIGURES / "llama3b_seqfull_dormant_tau1_1x6.pdf",
        out_png=ARTIFACT_DIR / "llama3b_seqfull_dormant_tau1_1x6_v9.png",
        extra_top_pad_tasks=("math", "function_call", "translation", "planning"),
    )

    # 4. Dormant Neurons (tau = 10)
    dm10_x, dm10_y, dm10_sx, dm10_sy = load_metric_matrix(lambda d, t: read_dormant(d, t, tau=10.0))
    plot_1x6_strip(
        dm10_x, dm10_y, dm10_sx, dm10_sy,
        xlim=(99.83, 99.985),
        xticks=[99.85, 99.95],
        xlabel=r"Dormant Neurons ($\tau=10$, %)",
        box_locs=["upper left", "upper left", "upper right", "upper left", "upper right", "upper left"],
        out_pdf=FIGURES / "llama3b_seqfull_dormant_tau10_1x6.pdf",
        out_png=ARTIFACT_DIR / "llama3b_seqfull_dormant_tau10_1x6_v8.png",
        extra_top_pad_tasks=("safety", "function_call", "planning"),
    )


if __name__ == "__main__":
    main()
