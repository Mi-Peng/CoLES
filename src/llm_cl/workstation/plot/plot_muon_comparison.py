"""ICML figure (two-column 1x4: muon_vs_adamw.pdf; single-column 2x2: muon_vs_adamw_1col.pdf) comparing AdamW (1e-5) vs. Muon (1e-5) vs. Muon with planning-stage lr 2e-5
across 4 models.

"Muon (Plan 2e-5)" = ablation/cl_muon_plan2e-5_cosine: Muon 1e-5 for every stage except 05_planning (2e-5);
stages 01-04 are shared with Muon (1e-5), so panels (c)/(d) are identical for the two Muon runs.
The all-stages Muon 2e-5 run (ablation/cl_muon_lr2e-5_cosine) was dropped from this figure; the previous version is
kept as plot_muon_comparison.muon2e-5.bak.py / muon_vs_adamw.muon2e-5.bak.pdf.

Panels:
  (a) Final ACC (T1-T6)
  (b) Final rBWT (T1-T6)   -- Llama3B Muon runs are positive because planning (diag ~15) improves during the code stage
  (c) ACC at T4 (T1-T4)
  (d) rBWT at T4 (T1-T4)

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_muon_comparison.py
"""

import glob
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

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

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]

MODELS = [
    ("llama1b", "Llama1B"),
    ("llama3b", "Llama3B"),
    ("qwen1.7b", "Qwen1.7B"),
    ("qwen4b", "Qwen4B"),
]

ARTIFACT_DIR = FIGURES

COLORS = {
    "AdamW": "#5F6A7A",  # 中度冷灰
    "Muon":  "#5DA5F8",  # 亮天蓝
    "Muon*": "#1E3A8A",  # 深宝蓝
}

METHODS = [
    ("AdamW", "cl_cosine", COLORS["AdamW"]),
    ("Muon", "ablation/cl_muon_cosine", COLORS["Muon"]),
    ("Muon*", "ablation/cl_muon_plan2e-5_cosine", COLORS["Muon*"]),
]

GRID_COLOR = "#E5E7EB"
SPINE_COLOR = "#64748B"


def task_score(stage_dir: Path, task: str) -> float:
    metrics = READERS[task](stage_dir)
    comb = COMBINE.get(task)
    return float(comb(*metrics)) if comb else float(np.mean(metrics))


def load_metrics(rel_dir: str, prefix: str):
    rd = Path(sorted(glob.glob(f"{OUT}/{rel_dir}/{prefix}_*"))[-1])
    diag = [task_score(rd / STAGES[i], ORDER[i]) for i in range(6)]
    t4_scores = [task_score(rd / STAGES[3], ORDER[j]) for j in range(4)]
    final = [task_score(rd / STAGES[5], ORDER[j]) for j in range(6)]
    acc_t4 = float(np.mean(t4_scores))
    rbwt_t4 = float(np.mean([(t4_scores[i] - diag[i]) / diag[i] * 100.0 for i in range(3)]))
    acc = float(np.mean(final))
    plan_final = float(final[4])
    plan_diag = float(diag[4])
    rbwt4 = float(np.mean([(final[i] - diag[i]) / diag[i] * 100.0 for i in range(4)]))
    rbwt_all = float(np.mean([(final[i] - diag[i]) / diag[i] * 100.0 for i in range(5)]))
    return {
        "acc_t4": acc_t4,
        "rbwt_t4": rbwt_t4,
        "acc": acc,
        "plan_final": plan_final,
        "plan_diag": plan_diag,
        "rbwt4": rbwt4,
        "rbwt_all": rbwt_all,
    }


RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.70,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# (metric key, title, ylabel, ylim, yticks, is_neg)
PANELS = [
    ("acc", "(a) Final ACC (T1–T6)", "ACC (%)", (0, 76), [0, 20, 40, 60], False),
    ("rbwt_all", "(b) Final rBWT (T1–T6)", "rBWT (%)", (-42.5, 18.5), [-40, -30, -20, -10, 0, 10], True),
    ("acc_t4", "(c) ACC at T4 (T1–T4)", "ACC (%)", (0, 76), [0, 20, 40, 60], False),
    ("rbwt_t4", "(d) rBWT at T4 (T1–T4)", "rBWT (%)", (-42.5, 4.5), [-40, -30, -20, -10, 0], True),
]

X_LABELS_2LINE = ["Llama\n1B", "Llama\n3B", "Qwen\n1.7B", "Qwen\n4B"]
X_LABELS_1LINE = ["L-1B", "L-3B", "Q-1.7B", "Q-4B"]


def load_data():
    return {
        m_label: [load_metrics(rel, pfx) for pfx, _ in MODELS]
        for m_label, rel, _ in METHODS
    }


def draw_panel(ax, data, panel, x_labels, fs):
    """Draw one grouped-bar panel. `fs` holds font sizes / label offsets so both layouts share one code path."""
    key, title, ylabel, ylim, yticks, is_neg = panel
    xs = np.arange(len(MODELS))
    bar_w = 0.265
    offsets = [-bar_w, 0.0, bar_w]
    # Label offsets are given in points and converted to data units so they scale with panel height.
    pts_per_unit = ax.get_window_extent().height / ax.figure.dpi * 72 / (ylim[1] - ylim[0])
    gap = fs["label_gap_pt"] / pts_per_unit
    stagger = fs["stagger_pt"] / pts_per_unit

    ax.grid(True, axis="y", linestyle="--", linewidth=0.45, color=GRID_COLOR, alpha=0.95, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.52, len(MODELS) - 0.48)
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=fs["xtick"], fontweight="semibold", color="#1e293b", linespacing=1.05)
    ax.tick_params(axis="x", length=2.0, pad=fs["xpad"])
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelsize=fs["ytick"], colors="#334155", length=2.0, pad=1.5)
    ax.set_ylabel(ylabel, fontsize=fs["ylabel"], fontweight="bold", color="#0f172a", labelpad=1.5)
    if title:
        ax.set_title(title, fontsize=fs["title"], fontweight="bold", color="#0f172a", pad=fs["title_pad"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if is_neg:
        ax.axhline(0.0, color="#64748B", linewidth=0.85, zorder=4)

    # Last negative label y per model group: adjacent bars with near-equal values
    # (e.g. the two Muon runs share T1-T4) would print overlapping labels, so drop the later one lower.
    prev_neg_label_y = {}
    for (m_label, _, colr), off in zip(METHODS, offsets):
        vals = [d[key] for d in data[m_label]]
        bars = ax.bar(
            xs + off, vals, width=bar_w * 0.92,
            color=colr, alpha=1.0, edgecolor="white", linewidth=0.40, zorder=3,
        )
        for gi, (b, v) in enumerate(zip(bars, vals)):
            cx = b.get_x() + b.get_width() / 2
            if is_neg and v < 0:
                txt = f"{v:.1f}" if abs(v) < 0.95 else f"{v:.0f}"
                y = v - gap
                if gi in prev_neg_label_y and abs(y - prev_neg_label_y[gi]) < 0.5 * stagger:
                    y = prev_neg_label_y[gi] - stagger
                prev_neg_label_y[gi] = y
                ax.text(cx, y, txt, ha="center", va="top", fontsize=fs["value"], color="#374151")
            elif is_neg and v >= 0:
                ax.text(cx, v + gap, f"+{v:.0f}" if round(v) > 0 else "0",
                        ha="center", va="bottom", fontsize=fs["value"], color="#374151")
            else:
                ax.text(cx, v + gap, f"{v:.0f}", ha="center", va="bottom", fontsize=fs["value"], color="#374151")


def legend_handles():
    return [
        mpatches.Patch(facecolor=colr, alpha=1.0, edgecolor="white", label=m_label)
        for m_label, _, colr in METHODS
    ]


def main(out_pdf: Path = None, extra_png: Path = None, data=None):
    """Two-column (6.75 in) 1x4 layout."""
    data = data or load_data()
    fs = dict(xtick=5.7, xpad=2.2, ytick=5.9, ylabel=6.5, title=6.9, title_pad=5.5, value=4.5,
              label_gap_pt=1.4, stagger_pt=4.6)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.36))
        fig.subplots_adjust(left=0.062, right=0.992, top=0.865, bottom=0.255, wspace=0.28)
        for ax, panel in zip(axes, PANELS):
            draw_panel(ax, data, panel, X_LABELS_2LINE, fs)

        center = 0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1)
        fig.legend(
            handles=legend_handles(), loc="lower center", bbox_to_anchor=(center, 0.018),
            ncol=3, frameon=False, fontsize=7.0, columnspacing=2.2, handlelength=1.6, handletextpad=0.45,
        )
        fig.patch.set_facecolor("white")
        if out_pdf is None:
            out_pdf = FIGURES / "muon_vs_adamw.pdf"
        fig.savefig(out_pdf, dpi=300)
        if extra_png is not None:
            fig.savefig(extra_png, dpi=300)
        plt.close(fig)
        print(f"Saved: {out_pdf}")


def main_1col(out_pdf: Path = None, extra_png: Path = None, data=None):
    """Single-column (3.25 in) 1x2 layout with final-stage ACC and rBWT, no subtitles, in-subplot legends."""
    data = data or load_data()
    fs = dict(xtick=5.1, xpad=1.6, ytick=5.1, ylabel=5.7, title=5.9, title_pad=0.0, value=4.1,
              label_gap_pt=1.2, stagger_pt=4.2)
    panels = [
        ("acc", "", "ACC (%)", (0, 78), [0, 20, 40, 60], False),
        ("rbwt_all", "", "rBWT", (-31.0, 18.5), [-20, -10, 0, 10], True),
    ]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.32))
        fig.subplots_adjust(left=0.105, right=0.995, top=0.965, bottom=0.135, wspace=0.30)
        for ax, panel in zip(axes, panels):
            draw_panel(ax, data, panel, X_LABELS_1LINE, fs)

        leg_kw = dict(
            handles=legend_handles(),
            ncol=1,
            fontsize=5.1,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.86,
            labelspacing=0.22,
            handlelength=1.15,
            handleheight=0.75,
            handletextpad=0.35,
            borderpad=0.20,
            borderaxespad=0.30,
        )
        axes[0].legend(loc="upper left", **leg_kw)
        axes[1].legend(loc="lower right", **leg_kw)

        fig.patch.set_facecolor("white")
        if out_pdf is None:
            out_pdf = FIGURES / "muon_vs_adamw_1col.pdf"
        fig.savefig(out_pdf, dpi=300)
        if extra_png is not None:
            fig.savefig(extra_png, dpi=300)
        plt.close(fig)
        print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    d = load_data()
    main(data=d)
    main_1col(extra_png=ARTIFACT_DIR / "muon_vs_adamw_1col_v2.png", data=d)
