"""Distribution of per-sample plasticity across all 6 tasks on pretrained Llama-3.2-3B,
before vs. after response-length normalization (multiplying by |y_i|).

Outputs:
  - /scratch/pawsey1015/pmi/llm_cl/output/figures/plasticity_length_norm.pdf
  - /scratch/pawsey1015/pmi/.gemini/antigravity/brain/4b310e5e-5094-4f73-898e-41bd47fcb903/plasticity_length_norm_v3.png

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_plasticity_length_norm.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
BASE_DIR = Path("/scratch/pawsey1015/pmi/llm_cl/output/pretrain/llama3b/ablation")
ARTIFACT_DIR = FIGURES

TASKS = ["safety", "math", "function_call", "translation", "planning", "code"]
TASK_NAMES = ["Safety", "Math", "Func. Call", "Trans.", "Planning", "Code"]
MED_LENGTHS = ["(14)", "(129)", "(35)", "(37)", "(101)", "(131)"]

VIOLIN_FILL = "#7dd3fc"   # unified light sky-blue
VIOLIN_EDGE = "#3b82f6"   # crisp medium blue outline
MEAN_COLOR = "#ea580c"    # warm orange diamond
BAND_FILL = "#94a3b8"     # unified neutral slate median band across both subplots
BAND_LINE = "#475569"


def load_data():
    unnorm_logs, norm_logs = [], []
    unnorm_raw, norm_raw = [], []
    for t in TASKS:
        P = float(json.loads((BASE_DIR / f"grad_norm_{t}.summary.json").read_text())["num_parameters"])
        u_vals, n_vals = [], []
        with (BASE_DIR / f"grad_norm_{t}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                L = float(r["answer_tokens"])
                g2 = float(r["grad_sq_norm"])
                u_vals.append(g2 / P)
                n_vals.append(L * g2 / P)
        u_arr = np.asarray(u_vals, dtype=np.float64)
        n_arr = np.asarray(n_vals, dtype=np.float64)
        unnorm_raw.append(u_arr)
        norm_raw.append(n_arr)
        unnorm_logs.append(np.log10(u_arr))
        norm_logs.append(np.log10(n_arr))
    return unnorm_logs, norm_logs, unnorm_raw, norm_raw


def add_span_badge(ax, med_ratio: float, mean_ratio: float):
    """Add upper-right badge with normal-weight labels and bold numeric ratios."""
    row1 = HPacker(
        children=[
            TextArea("Median span: ", textprops=dict(fontsize=6.2, fontweight="normal", color="#334155")),
            TextArea(f"{med_ratio:.1f}\u00d7", textprops=dict(fontsize=6.2, fontweight="bold", color="#0f172a")),
        ],
        align="baseline",
        pad=0,
        sep=0.5,
    )
    row2 = HPacker(
        children=[
            TextArea("Mean span: ", textprops=dict(fontsize=6.2, fontweight="normal", color="#334155")),
            TextArea(f"{mean_ratio:.1f}\u00d7", textprops=dict(fontsize=6.2, fontweight="bold", color="#0f172a")),
        ],
        align="baseline",
        pad=0,
        sep=0.5,
    )
    vbox = VPacker(children=[row1, row2], align="right", pad=0, sep=2.2)
    anchored = AnchoredOffsetbox(
        loc="upper right",
        child=vbox,
        pad=0.22,
        borderpad=0.42,
        frameon=True,
        zorder=8,
    )
    anchored.patch.set_boxstyle("round,pad=0.10,rounding_size=0.22")
    anchored.patch.set_facecolor("white")
    anchored.patch.set_edgecolor("#94a3b8")
    anchored.patch.set_linewidth(0.75)
    anchored.patch.set_alpha(0.94)
    ax.add_artist(anchored)


def draw_panel(ax, log_data, raw_data, title, ylim, yticks, show_ylabel=True):
    xs = np.arange(len(TASKS))

    # Clip extreme 0.5% tails only for violin KDE smoothness (median/mean/IQR use exact full data)
    kde_data = [np.clip(d, np.percentile(d, 0.5), np.percentile(d, 99.5)) for d in log_data]

    parts = ax.violinplot(
        kde_data,
        positions=xs,
        widths=0.66,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.28,
    )
    for body in parts["bodies"]:
        body.set_facecolor(VIOLIN_FILL)
        body.set_edgecolor(VIOLIN_EDGE)
        body.set_alpha(0.38)
        body.set_linewidth(0.85)
        body.set_zorder(2)

    med_logs = []
    mean_vals = []
    for idx, (ld, rd) in enumerate(zip(log_data, raw_data)):
        q25, q50, q75 = np.percentile(ld, [25, 50, 75])
        q05, q95 = np.percentile(ld, [5, 95])
        m_log = np.log10(np.mean(rd))
        med_logs.append(q50)
        mean_vals.append(np.mean(rd))

        # 5th-95th whisker
        ax.plot([idx, idx], [q05, q95], color="#334155", lw=0.85, zorder=3)
        # IQR bar
        ax.plot([idx, idx], [q25, q75], color="#1e293b", lw=3.2, solid_capstyle="round", zorder=4)
        # Median white circle
        ax.scatter([idx], [q50], color="white", edgecolor="#0f172a", s=23, lw=0.95, zorder=5)
        # Smaller centered orange Mean diamond so white circle stays visible underneath
        ax.scatter([idx], [m_log], marker="D", color=MEAN_COLOR, edgecolor="white", s=8.0, lw=0.35, zorder=6)

    # Unified shaded horizontal band showing [min median, max median] across tasks
    med_min, med_max = min(med_logs), max(med_logs)
    med_ratio = (10 ** med_max) / (10 ** med_min)
    mean_ratio = max(mean_vals) / min(mean_vals)
    ax.axhspan(med_min, med_max, color=BAND_FILL, alpha=0.20, zorder=1)
    ax.axhline(med_min, color=BAND_LINE, lw=0.8, ls="--", alpha=0.85, zorder=1.5)
    ax.axhline(med_max, color=BAND_LINE, lw=0.8, ls="--", alpha=0.85, zorder=1.5)

    add_span_badge(ax, med_ratio, mean_ratio)

    ax.set_title(title, fontsize=7.6, fontweight="bold", color="#0f172a", pad=6.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(TASK_NAMES, fontsize=6.3, fontweight="bold", color="#0f172a")
    for idx, len_str in enumerate(MED_LENGTHS):
        ax.text(
            idx,
            -0.115,
            len_str,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=5.9,
            fontweight="normal",
            color="#475569",
        )

    ax.set_xlim(-0.55, len(TASKS) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.minorticks_off()

    if show_ylabel:
        ax.set_ylabel("Per-Sample Plasticity", fontsize=7.2, fontweight="bold", color="#1e293b", labelpad=4.0)
        ax.set_yticklabels([rf"$10^{{{int(y)}}}$" for y in yticks], fontsize=6.6, color="#334155")
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.yaxis.grid(True, which="major", linestyle="--", linewidth=0.5, color="#cbd5e1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="x", length=2.5, width=0.65, color="#64748b", pad=2.5)
    ax.tick_params(axis="y", which="major", length=3.0, width=0.65, color="#64748b", pad=2.0)


def main():
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    unnorm_logs, norm_logs, unnorm_raw, norm_raw = load_data()

    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.52), sharey=True)
        fig.subplots_adjust(left=0.085, right=0.988, top=0.88, bottom=0.225, wspace=0.07)

        shared_ylim = (-8.45, -2.85)
        shared_yticks = [-8, -7, -6, -5, -4, -3]

        draw_panel(
            ax1,
            unnorm_logs,
            unnorm_raw,
            title="(a) w/o Length-normalized",
            ylim=shared_ylim,
            yticks=shared_yticks,
            show_ylabel=True,
        )
        draw_panel(
            ax2,
            norm_logs,
            norm_raw,
            title="(b) w/ Length-normalized",
            ylim=shared_ylim,
            yticks=shared_yticks,
            show_ylabel=False,
        )

        # Shared legend at bottom
        h_iqr = mlines.Line2D([], [], color="#1e293b", lw=3.0, solid_capstyle="round", label="IQR")
        h_med = mlines.Line2D(
            [], [], marker="o", linestyle="none", markerfacecolor="white",
            markeredgecolor="#0f172a", markersize=4.8, markeredgewidth=0.95, label="Median",
        )
        h_mean = mlines.Line2D(
            [], [], marker="D", linestyle="none", markerfacecolor=MEAN_COLOR,
            markeredgecolor="white", markersize=3.6, markeredgewidth=0.45, label="Mean",
        )
        h_band = mpatches.Patch(
            facecolor=BAND_FILL, alpha=0.28, edgecolor=BAND_LINE,
            linestyle="--", lw=0.8, label="Cross-Task Median Band",
        )
        fig.legend(
            handles=[h_iqr, h_med, h_mean, h_band],
            loc="lower center",
            bbox_to_anchor=(0.535, 0.008),
            ncol=4,
            frameon=False,
            fontsize=6.4,
            handlelength=1.4,
            handletextpad=0.5,
            columnspacing=1.8,
        )

        out_pdf = FIGURES / "plasticity_length_norm.pdf"
        out_png = ARTIFACT_DIR / "plasticity_length_norm_v4.png"
        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved PDF: {out_pdf}")
        print(f"Saved PNG: {out_png}")


if __name__ == "__main__":
    main()
