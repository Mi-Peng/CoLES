"""Generate matching 1x6 Length-Normalized Gradient Plasticity vs. Task Performance strips
(6.75 x 1.22 in, Spearman's rho + top-right left-aligned Overall rho box) for all 4 models:
  - Llama-3.2-1B   -> llama1b_seqfull_plasticity_1x6.pdf
  - Llama-3.2-3B   -> llama3b_seqfull_plasticity_1x6.pdf
  - Qwen3-1.7B     -> qwen17b_seqfull_plasticity_1x6.pdf
  - Qwen3-4B       -> qwen4b_seqfull_plasticity_1x6.pdf

Skips any model whose 48 grad_norm_<task>.summary.json files are not yet complete on disk.

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_all_models_plasticity_1x6.py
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
from matplotlib.ticker import MaxNLocator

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

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]
TITLES_SHORT = ["T1: Safety", "T2: Math", "T3: Func. Call", "T4: Trans.", "T5: Planning", "T6: Code"]
N_CKPTS = 7
SCALE = 1e6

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

MODEL_SPECS = [
    dict(
        prefix="llama1b",
        slug="llama1b",
        cl_dir=OUT / "cl_cosine" / "llama1b_2026-11-23_18-53-52",
    ),
    dict(
        prefix="llama3b",
        slug="llama3b",
        cl_dir=OUT / "cl_cosine" / "llama3b_2026-11-23_18-39-03",
    ),
    dict(
        prefix="qwen1.7b",
        slug="qwen17b",
        cl_dir=OUT / "cl_cosine" / "qwen1.7b_2026-11-25_18-20-54",
    ),
    dict(
        prefix="qwen4b",
        slug="qwen4b",
        cl_dir=OUT / "cl_cosine" / "qwen4b_2026-11-25_18-20-54",
    ),
]


def spearman_rho(x, y) -> float:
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


def make_legend_handles(scale=0.86):
    return [
        mlines.Line2D([], [], color="none", marker="s", ms=3.6 * scale, mfc="white", mec="#334155", mew=0.85, label="Base"),
        mlines.Line2D([], [], color=COLOR_PRE, lw=0.85, ls="-", marker="o", ms=2.8 * scale, mec="white", mew=0.35, label="Before task ($t < i$)"),
        mlines.Line2D([], [], color=COLOR_TRAIN, lw=0.95, ls="-", marker="o", ms=3.3 * scale, mfc=COLOR_TRAIN, mec="white", mew=0.40, label="Learning task $i$"),
        mlines.Line2D([], [], color=COLOR_POST, lw=0.95, ls="-", marker="o", ms=3.1 * scale, mec="white", mew=0.35, label="After task ($t > i$)"),
        mlines.Line2D([], [], color="none", marker="*", ms=7.8 * scale, mfc=COLOR_SFT, mec="white", mew=0.40, label="Single-Task SFT"),
    ]


def load_model_data(spec):
    pfx = spec["prefix"]
    pre_dir = OUT / "pretrain" / pfx
    ckpt_dirs = [pre_dir] + [spec["cl_dir"] / st for st in STAGES]
    sft_root = OUT / "sft" / "full" / "sft_lr1e-5_cosine"
    sft_dirs = [Path(sorted(glob.glob(str(sft_root / f"{pfx}_{t}_*")))[-1]) for t in ORDER]

    missing = []
    for d in ckpt_dirs:
        for t in ORDER:
            if not (d / "ablation" / f"grad_norm_{t}.summary.json").exists():
                missing.append(str(d / "ablation" / f"grad_norm_{t}.summary.json"))
    for d, t in zip(sft_dirs, ORDER):
        if not (d / "ablation" / f"grad_norm_{t}.summary.json").exists():
            missing.append(str(d / "ablation" / f"grad_norm_{t}.summary.json"))
    if missing:
        print(f"[{pfx}] Skipping ({len(missing)}/48 probes not finished yet).")
        return None

    grads = np.array([[read_grad_sq(d, t) for t in ORDER] for d in ckpt_dirs], dtype=float)
    scores = np.array([[read_score(d, t) for t in ORDER] for d in ckpt_dirs], dtype=float)
    sft_grads = np.array([read_grad_sq(d, t) for d, t in zip(sft_dirs, ORDER)], dtype=float)
    sft_scores = np.array([read_score(d, t) for d, t in zip(sft_dirs, ORDER)], dtype=float)
    return grads, scores, sft_grads, sft_scores


def choose_xticks(xmax: float):
    if xmax <= 48:
        return (-2.0, max(43.0, xmax * 1.09)), [0, 20, 40]
    if xmax <= 95:
        return (-3.5, max(86.0, xmax * 1.09)), [0, 40, 80]
    top = float(np.ceil((xmax * 1.09) / 20.0) * 20.0)
    mid = int(round(top / 2.0, -1))
    return (-0.045 * top, top), [0, mid, int(mid * 2)]


def plot_model_1x6(spec, grads, scores, sft_grads, sft_scores):
    all_max_x = max(float(grads.max()), float(sft_grads.max()))
    shared_xlim, shared_xticks = choose_xticks(all_max_x)
    x_mid_val = 0.5 * (shared_xlim[0] + shared_xlim[1])

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 6, figsize=(6.75, 1.22), sharex=True, squeeze=False)
        fig.subplots_adjust(left=0.056, right=0.838, top=0.955, bottom=0.235, wspace=0.31)

        rhos = []
        for idx, task in enumerate(ORDER):
            ax = axes[0, idx]
            train_idx = idx + 1
            xs = grads[:, idx]
            ys = scores[:, idx]
            sx, sy = float(sft_grads[idx]), float(sft_scores[idx])

            rho_val = spearman_rho(xs, ys)
            rhos.append(rho_val)

            all_y = np.append(ys, sy)
            all_x = np.append(xs, sx)
            y_min_plot = min(-2.0, float(all_y.min()) - 0.08 * max(10.0, float(all_y.max())))
            y_span = max(8.0, float(all_y.max()) - y_min_plot)

            # Ensure upper-right box never touches right-half points (e.g. Base square or SFT star)
            right_pts = all_x > (shared_xlim[0] + 0.34 * (shared_xlim[1] - shared_xlim[0]))
            if np.any(right_pts):
                max_right_y = float(all_y[right_pts].max())
                needed_top = (max_right_y - y_min_plot) / 0.64 + y_min_plot
                y_top_plot = max(float(all_y.max()) + 0.20 * y_span, needed_top)
            else:
                y_top_plot = float(all_y.max()) + 0.20 * y_span
            ylim = (y_min_plot, y_top_plot)

            ax.set_xlim(*shared_xlim)
            ax.set_xticks(shared_xticks)
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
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

            ta_title = TextArea(TITLES_SHORT[idx], textprops=dict(fontsize=4.7, fontweight="bold", color="#0f172a"))
            rho_str = rf"$\rho = {rho_val:+.2f}$" if rho_val >= 0 else rf"$\rho = {rho_val:.2f}$"
            ta_r = TextArea(rho_str, textprops=dict(fontsize=4.4, color="#334155"))
            box = VPacker(children=[ta_title, ta_r], align="right", pad=0, sep=0.6)
            ab = AnchoredOffsetbox(
                loc="upper right",
                child=box,
                pad=0.08,
                borderpad=0.14,
                frameon=True,
                bbox_to_anchor=(1.0, 1.0),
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

        slug = spec["slug"]
        out_pdf = FIGURES / f"{slug}_seqfull_plasticity_1x6.pdf"
        out_png = ARTIFACT_DIR / f"{slug}_seqfull_plasticity_1x6_v2.png"
        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"[{spec['prefix']}] Saved PDF: {out_pdf} (Overall rho = {mean_rho:+.3f})")


def main():
    for spec in MODEL_SPECS:
        if spec["prefix"] == "llama3b":
            continue  # llama3b is maintained by plot_llama3b_plasticity_stages.py
        data = load_model_data(spec)
        if data is not None:
            plot_model_1x6(spec, *data)


if __name__ == "__main__":
    main()
