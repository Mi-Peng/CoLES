"""Single-column (3.25 in) 2x2 ACC-rBWT Trade-off Plane for LoRA Rank Ablation.

- x-axis: rBWT (further right = less forgetting)
- y-axis: ACC (%) (higher = better final accuracy)
- Thin solid trajectory lines recede into background; smaller/lighter r points are drawn
  on top of larger/darker r points so overlapping clusters (e.g. Qwen1.7B Merged) stay visible.
- Color semantics aligned with rest of paper: Crimson-Red (Shared, matching SeqLoRA),
  Deep Teal (Merged), Royal Blue star (SeqFull).
- Single-row compact footer legend; the r key reads 'small dot -> large dot  r: 16->256'.

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_lora_tradeoff_plane.py
Output:
    lora_rank_tradeoff_1col.pdf under output/figures.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
RANKS = [16, 32, 64, 128, 256]
MODELS = ["Llama1B", "Llama3B", "Qwen1.7B", "Qwen4B"]

# model -> method -> [(ACC, rBWT %) per rank in RANKS]
DATA = {
    "Llama1B": {
        "Shared": [(22.89, -37.7), (21.55, -32.0), (24.33, -39.4), (26.40, -27.6), (27.64, -29.6)],
        "Merged": [(28.34, -30.6), (29.25, -30.0), (30.01, -23.7), (30.50, -25.6), (31.39, -22.1)],
    },
    "Llama3B": {
        "Shared": [(29.10, -32.2), (33.40, -17.6), (32.12, -30.3), (36.55, -21.8), (34.96, -30.8)],
        "Merged": [(38.70, -20.3), (40.12, -13.9), (40.72, -16.3), (41.95, -11.7), (44.11, -10.7)],
    },
    "Qwen1.7B": {
        "Shared": [(43.54, -22.4), (43.45, -20.7), (45.81, -17.8), (46.78, -14.3), (47.21, -13.7)],
        "Merged": [(48.23, -12.0), (47.46, -12.1), (47.94, -12.7), (48.30, -12.1), (47.99, -12.4)],
    },
    "Qwen4B": {
        "Shared": [(55.77, -10.8), (57.72, -4.9), (58.84, -6.1), (60.38, -2.8), (61.97, 0.8)],
        "Merged": [(58.58, -5.2), (59.56, -3.8), (60.03, -3.7), (61.10, -1.0), (61.39, -0.4)],
    },
}
SEQ_FULL = {
    "Llama1B": (33.06, -13.3),
    "Llama3B": (45.12, -12.7),
    "Qwen1.7B": (54.21, -2.9),
    "Qwen4B": (65.94, 1.8),
}

# Fixed color per method; marker size alone encodes rank r in {16, 32, 64, 128, 256}
COLOR_SHARED = "#dc2626"
COLOR_MERGED = "#0f766e"
COLOR_FULL = "#2563eb"
SIZES = [14, 21, 29, 38, 48]

# Per-panel clean axis limits & ticks: (xlim, xticks, ylim, yticks)
PANEL_CFG = {
    "Llama1B":  ((-42.0, -7.8),  [-40, -30, -20, -10], (19.5, 36.2), [20, 25, 30, 35]),
    "Llama3B":  ((-35.5, -7.5),  [-35, -25, -15],      (27.0, 47.5), [30, 35, 40, 45]),
    "Qwen1.7B": ((-24.5, 1.8),   [-20, -10, 0],        (41.5, 56.5), [45, 50, 55]),
    "Qwen4B":   ((-12.2, 3.8),   [-10, -5, 0],         (54.2, 68.0), [55, 60, 65]),
}


class RankSizeKey:
    """Placeholder legend handle for the r = 16 -> 256 marker-size key."""


class HandlerRankSize(HandlerBase):
    """Draws a small dot, an arrow and a large dot: marker size grows with r."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        y = height / 2 - ydescent
        x0, x1 = -xdescent + 0.08 * width, -xdescent + 0.86 * width
        kw = dict(ls="none", marker="o", mfc="#475569", mec="white", mew=0.35, transform=trans)
        small = Line2D([x0], [y], ms=3.2, **kw)
        big = Line2D([x1], [y], ms=5.8, **kw)
        arrow = FancyArrowPatch((x0 + 2.5, y), (x1 - 3.9, y), arrowstyle="-|>", mutation_scale=4.0,
                                lw=0.6, color="#64748b", shrinkA=0, shrinkB=0, transform=trans)
        return [arrow, small, big]


def draw_trajectory(ax, pts, color, marker, line_z=2.5):
    xs = [p[1] for p in pts]  # rBWT
    ys = [p[0] for p in pts]  # ACC
    ax.plot(
        xs, ys, color=color, ls="-", lw=0.85, alpha=0.90, zorder=line_z,
    )
    # Draw from largest r (256) down to smallest r (16) so small points float cleanly on top
    for i in range(len(pts) - 1, -1, -1):
        ax.scatter(
            [xs[i]], [ys[i]], s=SIZES[i], marker=marker, color=color,
            edgecolors="white", linewidths=0.65, zorder=5.0 - i * 0.2,
        )


def main(out_pdf: Path = FIGURES / "lora_rank_tradeoff_1col.pdf", extra_png: Path = None):
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.4,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "axes.titlesize": 7.3,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#64748b",
        "axes.linewidth": 0.70,
    }
    with plt.rc_context(rc):
        # Exact ICML single-column width = 3.25 in (1.000x print scale), tighter height with 1-row legend
        fig, axes = plt.subplots(2, 2, figsize=(3.25, 2.92))
        fig.subplots_adjust(left=0.125, right=0.980, top=0.922, bottom=0.190, hspace=0.33, wspace=0.23)

        for idx, model in enumerate(MODELS):
            r_idx, c_idx = divmod(idx, 2)
            ax = axes[r_idx, c_idx]
            xlim, xticks, ylim, yticks = PANEL_CFG[model]

            ax.grid(True, linestyle="--", linewidth=0.42, color="#e2e8f0", alpha=0.95, zorder=0)
            ax.set_axisbelow(True)

            if xlim[0] < 0.0 < xlim[1]:
                ax.axvline(0.0, color="#9ca3af", ls=":", lw=0.85, zorder=1.5)

            draw_trajectory(ax, DATA[model]["Shared"], COLOR_SHARED, "o", line_z=2.5)
            draw_trajectory(ax, DATA[model]["Merged"], COLOR_MERGED, "s", line_z=2.7)

            f_acc, f_rbwt = SEQ_FULL[model]
            ax.scatter(
                [f_rbwt], [f_acc], s=68, marker="*", color=COLOR_FULL,
                edgecolors="white", linewidths=0.45, zorder=7,
            )

            # Direction cue in top-right of first panel only
            if idx == 0:
                ax.text(
                    0.97, 0.96, "better \u2197",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=5.6, style="italic", color="#64748b", zorder=8,
                )

            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_title(model, color="#0f172a", pad=3.5)
            ax.tick_params(axis="both", length=2.2, pad=1.6, colors="#334155")

        # Centered axis titles (snug to y-axis ticks)
        ymid = 0.5 * (axes[1, 0].get_position().y0 + axes[0, 0].get_position().y1)
        fig.text(
            0.032, ymid, "ACC (%)",
            rotation=90, ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#0f172a",
        )
        xmid = 0.5 * (axes[0, 0].get_position().x0 + axes[0, 1].get_position().x1)
        fig.text(
            xmid, 0.092, "rBWT",
            ha="center", fontsize=6.9, fontweight="bold", color="#0f172a",
        )

        # Single compact bottom legend row: methods + size-only r=16 / r=256 key
        handles = [
            Line2D([], [], color=COLOR_SHARED, ls="-", lw=0.85, marker="o", ms=4.0,
                   mfc=COLOR_SHARED, mec="white", mew=0.45, label="Shared"),
            Line2D([], [], color=COLOR_MERGED, ls="-", lw=0.85, marker="s", ms=3.8,
                   mfc=COLOR_MERGED, mec="white", mew=0.45, label="Merged"),
            Line2D([], [], color="none", marker="*", ms=6.2, mfc=COLOR_FULL,
                   mec="white", mew=0.35, label=r"$\mathit{Seq}$Full"),
            RankSizeKey(),
        ]
        labels = [h.get_label() for h in handles[:-1]] + [r"$r$: 16$\rightarrow$256"]
        fig.legend(
            handles=handles, labels=labels, handler_map={RankSizeKey: HandlerRankSize()},
            loc="lower center", ncol=4, frameon=False, fontsize=5.8,
            bbox_to_anchor=(0.515, 0.008), handlelength=2.4, handletextpad=0.35, columnspacing=0.9,
        )

        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        if extra_png is not None:
            fig.savefig(extra_png, dpi=300)
        plt.close(fig)
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
