"""Compact ICML-width (6.75 in) 2x4 Replay figure: Top = ACC (%), Bottom = rBWT (%).

- Exact ICML two-column width = 6.75 in, compact height = 2.32 in (~12% shorter than 2.63 in).
- Uses matched-LR multi-task references: JointFull (1e-5 cosine) and JointLoRA (1e-4 cosine).
- Clean single-line x-ticks (0%, 0.01%, 0.1%, 1%) with subtle // axis-break between 0% and 0.01%;
  approximate sample counts (~10 / ~100 / ~1k) belong in the figure caption.
- Bottom rBWT row shares a single y-axis across all four models with a soft gray dotted y=0 line.

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_replay_acc_rbwt.py

Output (under output/figures):
    replay_acc_rbwt.pdf        plain lines
    replay_acc_rbwt_rich.pdf   main(rich=True): both ACC and rBWT rows shade the SeqFull-SeqLoRA gap
                               in soft gray, and the ACC row labels the SeqLoRA gain at 1%
"""

import glob
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")

_spec = importlib.util.spec_from_file_location("dumbbell", HERE / "plot_sft_dumbbell.py")
dumbbell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dumbbell)

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]
RATIOS = [
    ("0%", None),
    ("0.01%", "0.0001"),
    ("0.1%", "0.001"),
    ("1%", "0.01"),
]

COLOR_FULL = "#2563eb"
COLOR_LORA = "#dc2626"
COLOR_ZERO = "#9ca3af"
GRID_COLOR = "#e2e8f0"
SPINE_COLOR = "#64748b"

MODELS = [
    ("llama1b", "Llama1B"),
    ("llama3b", "Llama3B"),
    ("qwen1.7b", "Qwen1.7B"),
    ("qwen4b", "Qwen4B"),
]

# Clean 3-4 tick ACC y-axes per model
ACC_YCFG = {
    "llama1b":  ((20.0, 39.5), [25, 30, 35]),
    "llama3b":  ((26.5, 54.0), [30, 40, 50]),
    "qwen1.7b": ((41.0, 59.0), [45, 50, 55]),
    "qwen4b":   ((53.0, 69.5), [55, 60, 65]),
}
RBWT_YLIM = (-42.0, 10.0)
RBWT_YTICKS = [-40, -20, 0]


def task_score(stage_dir: Path, task: str) -> float:
    metrics = dumbbell.READERS[task](stage_dir)
    comb = dumbbell.COMBINE.get(task)
    return float(comb(*metrics)) if comb else float(np.mean(metrics))


def eval_acc(stage_dir: Path) -> float:
    return float(np.mean([task_score(stage_dir, t) for t in ORDER]))


def eval_acc_and_rbwt(run_dir: Path):
    R = [[task_score(run_dir / st, t) for t in ORDER] for st in STAGES]
    acc = float(np.mean(R[5]))
    rbwt = float(np.mean([(R[5][i] - R[i][i]) / R[i][i] * 100.0 for i in range(5)]))
    return acc, rbwt


def latest_dir(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No directory matched: {pattern}")
    return Path(matches[-1])


def load_all(prefix: str):
    f_acc, l_acc, f_rbwt, l_rbwt = [], [], [], []
    for _, tag in RATIOS:
        if tag is None:
            fd = latest_dir(f"{OUT}/cl_cosine/{prefix}_*")
            ld = latest_dir(f"{OUT}/cl_shared_lora_cosine/{prefix}_*")
        else:
            fd = latest_dir(f"{OUT}/cl_replay/{prefix}_replay{tag}_*")
            ld = latest_dir(f"{OUT}/cl_lora_replay/{prefix}_lora_replay{tag}_*")
        fa, fr = eval_acc_and_rbwt(fd)
        la, lr = eval_acc_and_rbwt(ld)
        f_acc.append(fa)
        l_acc.append(la)
        f_rbwt.append(fr)
        l_rbwt.append(lr)

    # Matched-LR multi-task references: 1e-5 (Full) and 1e-4 (LoRA), cosine
    jf = eval_acc(latest_dir(f"{OUT}/joint/full/joint_lr1e-5_cosine/{prefix}_*"))
    jl = eval_acc(latest_dir(f"{OUT}/joint/lora/joint_lora_lr1e-4_cosine/{prefix}_*"))
    return f_acc, l_acc, f_rbwt, l_rbwt, jf, jl


def draw_x_break(ax, x_break=0.45):
    """Draw a crisp subtle // break mark on the bottom x-spine between 0% and 0.01%."""
    trans = ax.get_xaxis_transform()
    ax.plot([x_break - 0.08, x_break + 0.08], [0, 0], transform=trans,
            color="white", linewidth=2.4, clip_on=False, zorder=8)
    dx, dy = 0.042, 0.045
    for offset in (-0.048, 0.048):
        ax.plot([x_break + offset - dx, x_break + offset + dx], [-dy, dy],
                transform=trans, color=SPINE_COLOR, linewidth=0.75, clip_on=False, zorder=9)


def main(extra_png: Path = None, rich: bool = False, models=None, out_tag: str = ""):
    """models=None: all 4 models, ICML two-column figure (6.75 in). A subset (e.g. Llama3B + Qwen1.7B) gives a
    single-column figure (3.25 in) with a two-row legend; out_tag is appended to the output file name."""
    models = MODELS if models is None else models
    single_col = len(models) <= 2
    show_gap = rich
    gap_in_legend = rich and not single_col   # single-column: shading kept, legend entry dropped
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.70,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(rc):
        if single_col:
            # ICML single-column width = 3.25 in; same panel size as the 4-model figure, legend in two rows
            fig, axes = plt.subplots(2, len(models), figsize=(3.25, 2.28), squeeze=False)
            fig.subplots_adjust(left=0.150, right=0.985, top=0.907, bottom=0.242, wspace=0.26, hspace=0.15)
        else:
            # Exact ICML two-column width = 6.75 in (1.000x print scale), height = 2.48 in for clean xlabel-legend gap
            fig, axes = plt.subplots(2, len(models), figsize=(6.75, 2.48), squeeze=False)
            fig.subplots_adjust(left=0.075, right=0.990, top=0.910, bottom=0.252, wspace=0.18, hspace=0.15)

        xs = np.arange(len(RATIOS))
        x_min, x_max = -0.28, 3.28
        x_labels = [lab for lab, _ in RATIOS]

        for col, (prefix, title) in enumerate(models):
            f_acc, l_acc, f_rbwt, l_rbwt, jf, jl = load_all(prefix)
            print(
                f"{title:8s} | Full={[round(v, 2) for v in f_acc]} (JF 1e-5={jf:.2f}) | "
                f"LoRA={[round(v, 2) for v in l_acc]} (JL 1e-4={jl:.2f})"
            )
            acc_ylim, acc_yticks = ACC_YCFG[prefix]

            # ---- Top Row: ACC (%) ----
            ax_top = axes[0, col]
            ax_top.grid(True, which="major", linestyle="--", linewidth=0.45, color=GRID_COLOR, alpha=0.95, zorder=0)
            ax_top.set_axisbelow(True)
            ax_top.set_xlim(x_min, x_max)
            ax_top.set_ylim(*acc_ylim)
            ax_top.set_xticks(xs)
            ax_top.set_xticklabels([])
            ax_top.tick_params(axis="x", length=0)
            ax_top.set_yticks(acc_yticks)
            ax_top.tick_params(axis="y", labelsize=6.2, colors="#334155", length=2.2, pad=1.8)
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            ax_top.set_title(title, fontsize=7.5, fontweight="bold", color="#0f172a", pad=4.0)
            if col == 0:
                ax_top.set_ylabel("ACC (%)", fontsize=7.0, fontweight="bold", color="#0f172a", labelpad=2.5)

            ax_top.axhline(jf, color=COLOR_FULL, linestyle=(0, (4.8, 2.3)), linewidth=1.0, alpha=0.80, zorder=2)
            ax_top.axhline(jl, color=COLOR_LORA, linestyle=(0, (4.8, 2.3)), linewidth=1.0, alpha=0.80, zorder=2)

            if show_gap:
                # Full-LoRA gap, shrinking as replay grows
                ax_top.fill_between(xs, l_acc, f_acc, color="#94a3b8", alpha=0.16, linewidth=0, zorder=1)
            if rich:
                gain = l_acc[-1] - l_acc[0]
                # single-column: right-align at the last point so the label stays inside the figure
                ax_top.annotate(f"{gain:+.1f}", (xs[-1], l_acc[-1]), xytext=(3.0 if single_col else 0, -4.5),
                                textcoords="offset points", ha="right" if single_col else "center",
                                va="top", fontsize=6.0,
                                fontweight="bold", color=COLOR_LORA, zorder=6)
            ax_top.plot(xs, f_acc, color=COLOR_FULL, linewidth=1.40, marker="o", markersize=4.0,
                        markerfacecolor=COLOR_FULL, markeredgecolor="white", markeredgewidth=0.55, zorder=4)
            ax_top.plot(xs, l_acc, color=COLOR_LORA, linewidth=1.40, marker="D", markersize=3.5,
                        markerfacecolor=COLOR_LORA, markeredgecolor="white", markeredgewidth=0.55, zorder=5)
            draw_x_break(ax_top)

            # ---- Bottom Row: rBWT (%) (shared y-axis) ----
            ax_bot = axes[1, col]
            ax_bot.grid(True, which="major", linestyle="--", linewidth=0.45, color=GRID_COLOR, alpha=0.95, zorder=0)
            ax_bot.set_axisbelow(True)
            ax_bot.set_xlim(x_min, x_max)
            ax_bot.set_ylim(*RBWT_YLIM)
            ax_bot.set_xticks(xs)
            ax_bot.set_xticklabels(x_labels, fontsize=6.3, color="#1e293b")
            ax_bot.tick_params(axis="x", length=2.2, pad=2.0)
            ax_bot.set_yticks(RBWT_YTICKS)
            if col == 0 or single_col:   # single-column: label the shared rBWT axis on every panel
                ax_bot.tick_params(axis="y", labelsize=6.2, colors="#334155", length=2.2, pad=1.8)
                if col == 0:
                    ax_bot.set_ylabel("rBWT", fontsize=7.0, fontweight="bold", color="#0f172a", labelpad=2.5)
            else:
                ax_bot.set_yticklabels([])
                ax_bot.tick_params(axis="y", length=0)
            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)

            ax_bot.axhline(0.0, color=COLOR_ZERO, linestyle=":", linewidth=0.85, alpha=0.95, zorder=2)
            if show_gap:
                # Consistent Full-LoRA gap shading across both rows
                ax_bot.fill_between(xs, l_rbwt, f_rbwt, color="#94a3b8", alpha=0.16, linewidth=0, zorder=1)
            ax_bot.plot(xs, f_rbwt, color=COLOR_FULL, linewidth=1.40, marker="o", markersize=4.0,
                        markerfacecolor=COLOR_FULL, markeredgecolor="white", markeredgewidth=0.55, zorder=4)
            ax_bot.plot(xs, l_rbwt, color=COLOR_LORA, linewidth=1.40, marker="D", markersize=3.5,
                        markerfacecolor=COLOR_LORA, markeredgecolor="white", markeredgewidth=0.55, zorder=5)
            if rich and single_col:
                gain_rbwt = l_rbwt[-1] - l_rbwt[0]
                print(title, l_rbwt[0], l_rbwt[-1], gain_rbwt)
                ax_bot.annotate(f"{gain_rbwt:+.1f}", (xs[-1], l_rbwt[-1]),
                                xytext=(5.5, 3.1) if prefix == "llama3b" else (3.0, -9.0),
                                textcoords="offset points", ha="right",
                                va="bottom" if prefix == "llama3b" else "top",
                                fontsize=6.0, fontweight="bold", color=COLOR_LORA, zorder=6)
            draw_x_break(ax_bot)

        fig.align_ylabels(axes[:, 0])
        center = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        if not single_col:   # single-column: the ticks (0%, 0.01%, ...) already say it is the replay ratio
            fig.text(
                center, 0.128, "Replay Ratio",
                ha="center", fontsize=7.0, fontweight="semibold", color="#334155",
            )

        legend_handles = [
            mlines.Line2D([], [], color=COLOR_FULL, linewidth=1.40, marker="o", markersize=4.0,
                          markeredgecolor="white", markeredgewidth=0.5, label=r"$\mathit{Seq}$Full"),
            mlines.Line2D([], [], color=COLOR_LORA, linewidth=1.40, marker="D", markersize=3.6,
                          markeredgecolor="white", markeredgewidth=0.5, label=r"$\mathit{Seq}$LoRA"),
            mlines.Line2D([], [], color=COLOR_FULL, linewidth=1.05, linestyle=(0, (4.8, 2.3)),
                          label=r"$\mathit{Joint}$Full"),
            mlines.Line2D([], [], color=COLOR_LORA, linewidth=1.05, linestyle=(0, (4.8, 2.3)),
                          label=r"$\mathit{Joint}$LoRA"),
        ]
        if single_col:
            for handle in legend_handles[:2]:
                handle.set_label(handle.get_label() + " + Replay")
            # Matplotlib fills columns first. Keep both replay curves on the first row.
            legend_handles = [legend_handles[i] for i in (0, 2, 1, 3)]
        if gap_in_legend:
            legend_handles.append(mpatches.Patch(color="#94a3b8", alpha=0.35, linewidth=0,
                                                 label="Full$-$LoRA gap"))
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(center, 0.002 if single_col else 0.010),
            ncol=2 if single_col else len(legend_handles),
            labelspacing=0.26 if single_col else 0.5,
            frameon=False,
            fontsize=6.9,
            columnspacing=1.8 if single_col else 1.8,
            handlelength=1.6 if single_col else 2.0,
            handletextpad=0.4,
        )

        fig.patch.set_facecolor("white")
        out_pdf = FIGURES / (("replay_acc_rbwt_rich" if rich else "replay_acc_rbwt") + out_tag + ".pdf")
        fig.savefig(out_pdf, dpi=300)
        if extra_png is not None:
            fig.savefig(extra_png, dpi=300)
        plt.close(fig)
        print(f"Saved: {out_pdf}")


def plot_bars(out_pdf: Path = None, extra_png: Path = None):
    """ICML two-column (6.75 in) 2x4 paired slim bar chart (top ACC, bottom rBWT from y=0)."""
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.70,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, len(MODELS), figsize=(6.75, 2.38), squeeze=False)
        fig.subplots_adjust(left=0.075, right=0.990, top=0.905, bottom=0.225, wspace=0.18, hspace=0.16)

        xs = np.arange(len(RATIOS))
        x_labels = [lab for lab, _ in RATIOS]
        bar_w = 0.34

        for col, (prefix, title) in enumerate(MODELS):
            f_acc, l_acc, f_rbwt, l_rbwt, jf, jl = load_all(prefix)
            acc_ylim, acc_yticks = ACC_YCFG[prefix]

            # ---- Top Row: ACC (%) ----
            ax_top = axes[0, col]
            ax_top.grid(True, axis="y", linestyle="--", linewidth=0.45, color=GRID_COLOR, alpha=0.95, zorder=0)
            ax_top.set_axisbelow(True)
            ax_top.set_xlim(-0.55, 3.55)
            ax_top.set_ylim(*acc_ylim)
            ax_top.set_xticks(xs)
            ax_top.set_xticklabels([])
            ax_top.tick_params(axis="x", length=0)
            ax_top.set_yticks(acc_yticks)
            ax_top.tick_params(axis="y", labelsize=6.2, colors="#334155", length=2.2, pad=1.8)
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            ax_top.set_title(title, fontsize=7.5, fontweight="bold", color="#0f172a", pad=4.0)
            if col == 0:
                ax_top.set_ylabel("ACC (%)", fontsize=7.0, fontweight="bold", color="#0f172a", labelpad=2.5)

            y0 = acc_ylim[0]
            ax_top.bar(xs - bar_w / 2, [v - y0 for v in f_acc], bottom=y0, width=bar_w,
                       color=COLOR_FULL, alpha=0.86, edgecolor="white", linewidth=0.45, zorder=3)
            ax_top.bar(xs + bar_w / 2, [v - y0 for v in l_acc], bottom=y0, width=bar_w,
                       color=COLOR_LORA, alpha=0.86, edgecolor="white", linewidth=0.45, zorder=3)
            ax_top.axhline(jf, color=COLOR_FULL, linestyle=(0, (4.5, 2.2)), linewidth=1.0, alpha=0.90, zorder=5)
            ax_top.axhline(jl, color=COLOR_LORA, linestyle=(0, (4.5, 2.2)), linewidth=1.0, alpha=0.90, zorder=5)

            # ---- Bottom Row: rBWT (%) growing downward from y=0 ----
            ax_bot = axes[1, col]
            ax_bot.grid(True, axis="y", linestyle="--", linewidth=0.45, color=GRID_COLOR, alpha=0.95, zorder=0)
            ax_bot.set_axisbelow(True)
            ax_bot.set_xlim(-0.55, 3.55)
            ax_bot.set_ylim(*RBWT_YLIM)
            ax_bot.set_xticks(xs)
            ax_bot.set_xticklabels(x_labels, fontsize=6.3, color="#1e293b")
            ax_bot.tick_params(axis="x", length=2.2, pad=2.0)
            ax_bot.set_yticks(RBWT_YTICKS)
            if col == 0:
                ax_bot.tick_params(axis="y", labelsize=6.2, colors="#334155", length=2.2, pad=1.8)
                ax_bot.set_ylabel("rBWT (%)", fontsize=7.0, fontweight="bold", color="#0f172a", labelpad=2.5)
            else:
                ax_bot.set_yticklabels([])
                ax_bot.tick_params(axis="y", length=0)
            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)

            ax_bot.axhline(0.0, color="#475569", linestyle="-", linewidth=0.75, alpha=0.85, zorder=4)
            ax_bot.bar(xs - bar_w / 2, f_rbwt, width=bar_w,
                       color=COLOR_FULL, alpha=0.86, edgecolor="white", linewidth=0.45, zorder=3)
            ax_bot.bar(xs + bar_w / 2, l_rbwt, width=bar_w,
                       color=COLOR_LORA, alpha=0.86, edgecolor="white", linewidth=0.45, zorder=3)

        fig.align_ylabels(axes[:, 0])
        center = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        fig.text(center, 0.105, "Replay Ratio", ha="center", fontsize=7.0, fontweight="semibold", color="#334155")

        handles = [
            mpatches.Patch(facecolor=COLOR_FULL, alpha=0.86, edgecolor="white", label=r"$\mathit{Seq}$Full"),
            mpatches.Patch(facecolor=COLOR_LORA, alpha=0.86, edgecolor="white", label=r"$\mathit{Seq}$LoRA"),
            mlines.Line2D([], [], color=COLOR_FULL, linewidth=1.05, linestyle=(0, (4.5, 2.2)), label=r"$\mathit{Joint}$Full"),
            mlines.Line2D([], [], color=COLOR_LORA, linewidth=1.05, linestyle=(0, (4.5, 2.2)), label=r"$\mathit{Joint}$LoRA"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, 0.010),
                   ncol=4, frameon=False, fontsize=6.9, columnspacing=2.0, handlelength=1.8, handletextpad=0.45)

        fig.patch.set_facecolor("white")
        if out_pdf is None:
            out_pdf = FIGURES / "replay_acc_rbwt_bars.pdf"
        fig.savefig(out_pdf, dpi=300)
        if extra_png is not None:
            fig.savefig(extra_png, dpi=300)
        plt.close(fig)
        print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    art = FIGURES
    main(extra_png=art / "replay_acc_rbwt_v7.png")
    main(rich=True, extra_png=art / "replay_acc_rbwt_rich_v2.png")
    main(rich=True, models=[("llama3b", "Llama3B"), ("qwen1.7b", "Qwen1.7B")], out_tag="_llama3b_qwen1.7b")
    plot_bars()
