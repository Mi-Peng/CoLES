"""Per-task dot plot of single-task SFT vs. LoRA vs. Base across four models.

Supports both 2x3 and 1x6 layouts:
- Thin light-gray solid connector from Base to min(Full, LoRA), and crisp dashed
  connector between LoRA and Full (highlighting the LoRA-vs-Full gap without overlap).
- Tight x-axis bounds starting from 0 with minimal side padding.
- 2x3 removes redundant "Score" labels on the top row; 1x6 uses a single centered
  bottom "Score" label.

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_sft_by_task.py

Outputs (under output/figures):
    sft_vs_lora_by_task.pdf      (2x3)
    sft_vs_lora_by_task_1x6.pdf  (1x6)
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("dumbbell", HERE / "plot_sft_dumbbell.py")
dumbbell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dumbbell)

COLOR_BASE = "#64748b"
COLOR_SFT = "#2563eb"
COLOR_LORA = "#dc2626"
COLOR_BASE_LINE = "#94a3b8"
COLOR_GAP_LINE = "#475569"

# Exact CL training order: (key, title, xmax, xticks_2x3, xticks_1x6)
TASK_PANELS = [
    ("safety", "Safety Guard", 100.5, [0, 25, 50, 75, 100], [0, 50, 100]),
    ("math", "Math Reasoning", 77.5, [0, 25, 50, 75], [0, 25, 50, 75]),
    ("function_call", "Function Calling", 83.5, [0, 20, 40, 60, 80], [0, 40, 80]),
    ("translation", "Translation", 41.2, [0, 10, 20, 30, 40], [0, 20, 40]),
    ("planning", "Plan Generation", 69.5, [0, 20, 40, 60], [0, 30, 60]),
    ("code", "Code Generation", 45.8, [0, 15, 30, 45], [0, 15, 30, 45]),
]


def _setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _load_all():
    loaded = []
    for prefix, title, sft_f, lora_f in dumbbell.MODELS:
        d = dumbbell.load_model(prefix, sft_f, lora_f)
        if d is not None:
            loaded.append((title, d))
    return loaded


def _draw_panel(ax, y_pos, base_vals, sft_vals, lora_vals, title, xlim, xticks,
                s_base, s_sft, s_lora, title_fs, tick_fs,
                lw_base=1.45, lw_gap=1.55, edge_base=2.0, edge_sft=0.8, edge_lora=1.15,
                grid_lw=0.75, title_pad=7):
    for row_i, y in enumerate(y_pos):
        if row_i % 2 == 0:
            ax.axhspan(y - 0.46, y + 0.46, color="#f1f5f9", alpha=0.65, zorder=0)

    for y, b, s, l in zip(y_pos, base_vals, sft_vals, lora_vals):
        lo = min(s, l)
        # Thin light-gray solid line from Base to the nearer of Full/LoRA
        ax.plot([b, lo], [y, y], color=COLOR_BASE_LINE, alpha=0.60,
                linestyle="-", linewidth=lw_base, zorder=1.8)
        # Crisp dashed connector between LoRA and Full
        ax.plot([s, l], [y, y], color=COLOR_GAP_LINE, alpha=0.88,
                linestyle="--", linewidth=lw_gap, zorder=2.2)

    ax.scatter(base_vals, y_pos, s=s_base, facecolors="#ffffff", edgecolors=COLOR_BASE,
               linewidths=edge_base, zorder=3)
    ax.scatter(sft_vals, y_pos, s=s_sft, marker="o", color=COLOR_SFT, alpha=0.92,
               edgecolors="#ffffff", linewidths=edge_sft, zorder=4)
    ax.scatter(lora_vals, y_pos, s=s_lora, marker="D", color=COLOR_LORA, alpha=0.96,
               edgecolors="#ffffff", linewidths=edge_lora, zorder=5)

    ax.set_title(title, fontsize=title_fs, fontweight="bold", color="#0f172a", pad=title_pad)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", labelsize=tick_fs, colors="#334155", length=2.8, pad=2.5)
    ax.xaxis.grid(True, linestyle="--", linewidth=grid_lw, color="#cbd5e1", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(-0.55, len(y_pos) - 0.45)
    ax.tick_params(axis="y", length=0)


def _legend_handles(scale=1.0, edge_base=2.0, edge_lora=1.0):
    return [
        mlines.Line2D([], [], color=COLOR_BASE, marker="o", markerfacecolor="#ffffff",
                      markeredgewidth=edge_base, linestyle="None", markersize=8.6 * scale, label="Base"),
        mlines.Line2D([], [], color=COLOR_SFT, marker="o", alpha=0.92, linestyle="None",
                      markersize=9.6 * scale, label="Full"),
        mlines.Line2D([], [], color=COLOR_LORA, marker="D", markeredgecolor="#ffffff",
                      markeredgewidth=edge_lora, alpha=0.96, linestyle="None", markersize=7.4 * scale, label="LoRA"),
    ]


def plot_2x3(loaded, extra_png: Path = None):
    _setup_rc()
    plt.rcParams["axes.linewidth"] = 0.70
    task_idx = {k: i for i, (k, _) in enumerate(dumbbell.TASKS)}
    model_names = [m for m, _ in loaded]
    y_pos = np.arange(len(model_names))[::-1].astype(float)

    # Exact ICML two-column width = 6.75 in, saved WITHOUT bbox_inches="tight" so LaTeX
    # \includegraphics[width=\textwidth] applies exact 1.000x scaling (zero font distortion).
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 2.42), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.092, right=0.990, top=0.925, bottom=0.175, hspace=0.48, wspace=0.10)

    for p_idx, (t_key, t_title, xmax, xticks_2x3, _) in enumerate(TASK_PANELS):
        r, c = divmod(p_idx, 3)
        ax = axes[r, c]
        ti = task_idx[t_key]
        xlim = (-0.050 * xmax, xmax)
        _draw_panel(
            ax, y_pos,
            [d["Base"][ti] for _, d in loaded],
            [d["SFT"][ti] for _, d in loaded],
            [d["LoRA"][ti] for _, d in loaded],
            t_title, xlim, xticks_2x3,
            s_base=22, s_sft=32, s_lora=14, title_fs=7.2, tick_fs=6.3,
            lw_base=0.90, lw_gap=1.15, edge_base=1.1, edge_sft=0.45, edge_lora=0.65,
            grid_lw=0.48, title_pad=3.2,
        )
        ax.tick_params(axis="x", pad=1.8)
        if c == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(model_names, fontsize=6.6, fontweight="bold", color="#1e293b")

    center = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    handles = [
        mlines.Line2D([], [], color=COLOR_BASE, marker="o", markerfacecolor="#ffffff",
                      markeredgewidth=1.1, linestyle="None", markersize=4.5, label="Base"),
        mlines.Line2D([], [], color=COLOR_SFT, marker="o", alpha=0.92, linestyle="None",
                      markersize=5.2, label="Full"),
        mlines.Line2D([], [], color=COLOR_LORA, marker="D", markeredgecolor="#ffffff",
                      markeredgewidth=0.6, alpha=0.96, linestyle="None", markersize=4.0, label="LoRA"),
        mlines.Line2D([], [], color=COLOR_GAP_LINE, linestyle="--", linewidth=1.15,
                      label="Full–LoRA gap"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center", bbox_to_anchor=(center, 0.008),
        ncol=4, frameon=False, fontsize=7.0, columnspacing=1.6, handletextpad=0.4,
    )

    fig.patch.set_facecolor("white")
    out_pdf = FIGURES / "sft_vs_lora_by_task.pdf"
    fig.savefig(out_pdf, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


def plot_1x6(loaded, extra_png: Path = None):
    _setup_rc()
    task_idx = {k: i for i, (k, _) in enumerate(dumbbell.TASKS)}
    model_names = [m for m, _ in loaded]
    y_pos = np.arange(len(model_names))[::-1].astype(float)

    fig, axes = plt.subplots(1, 6, figsize=(15.0, 2.55), sharey=True, squeeze=False)
    axes = axes[0]
    plt.subplots_adjust(wspace=0.13, top=0.73, bottom=0.22, left=0.075, right=0.992)

    for c, (t_key, t_title, xmax, _, xticks_1x6) in enumerate(TASK_PANELS):
        ax = axes[c]
        ti = task_idx[t_key]
        xlim = (-0.068 * xmax, xmax)
        _draw_panel(
            ax, y_pos,
            [d["Base"][ti] for _, d in loaded],
            [d["SFT"][ti] for _, d in loaded],
            [d["LoRA"][ti] for _, d in loaded],
            t_title, xlim, xticks_1x6,
            s_base=78, s_sft=102, s_lora=46, title_fs=11.3, tick_fs=9.8,
        )
        if c == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(model_names, fontsize=11.0, fontweight="bold", color="#0f172a")

    center = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(center, 0.03, "Score", ha="center", fontsize=11.5, fontweight="semibold", color="#334155")
    fig.legend(handles=_legend_handles(0.92), loc="upper center", bbox_to_anchor=(center, 0.99),
               ncol=3, frameon=False, fontsize=12.0, columnspacing=2.6)

    fig.patch.set_facecolor("white")
    out_pdf = FIGURES / "sft_vs_lora_by_task_1x6.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04, dpi=300)
    if extra_png is not None:
        fig.savefig(extra_png, bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


def main(png_2x3: Path = None, png_1x6: Path = None):
    loaded = _load_all()
    plot_2x3(loaded, png_2x3)
    plot_1x6(loaded, png_1x6)


if __name__ == "__main__":
    main()
