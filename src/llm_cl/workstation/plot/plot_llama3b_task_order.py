"""Compact single-column (3.25 in) diverging bar chart for Llama-3B task order ablation (10k/stage).

Compares final task scores and ACC relative to the default task order when format-sensitive tasks
(Function Calling & Planning) are placed (a) first vs. (b) last.

Outputs:
  - /scratch/pawsey1015/pmi/llm_cl/output/figures/llama3b_task_order.pdf
  - /scratch/pawsey1015/pmi/.gemini/antigravity/brain/4b310e5e-5094-4f73-898e-41bd47fcb903/llama3b_task_order_v1.png

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_llama3b_task_order.py
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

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
ROW_LABELS = ["Safety", "Math", "FC", "Trans.", "Plan.", "Code", "ACC"]

RUN_DEFAULT = OUT / "sub10k/cl_cosine/llama3b_2026-12-10_21-55-07"
RUN_FIRST = OUT / "sub10k/cl_cosine_order/llama3b_fmt_first_2026-12-11_22-29-58"
RUN_LAST = OUT / "sub10k/cl_cosine_order/llama3b_fmt_last_2026-12-11_22-30-02"

COLOR_POS = "#0F6292"
COLOR_NEG = "#C2411D"
COLOR_ZERO = "#5B6B7C"
COLOR_GRID = "#CBD5E1"
COLOR_ACC_BG = "#EDF3F8"
COLOR_TEXT = "#0F172A"


def task_score(d: Path, task: str) -> float:
    m = READERS[task](d)
    comb = COMBINE.get(task)
    return float(comb(*m)) if comb else float(np.mean(m))


def final_scores(run_dir: Path) -> np.ndarray:
    last_stage = sorted([p for p in run_dir.glob("0*") if p.is_dir() and "." not in p.name])[-1]
    sc = [task_score(last_stage, t) for t in ORDER]
    sc.append(float(np.mean(sc)))
    return np.array(sc, dtype=float)


def main():
    s_def = final_scores(RUN_DEFAULT)
    d_first = final_scores(RUN_FIRST) - s_def
    d_last = final_scores(RUN_LAST) - s_def

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    with plt.rc_context(rc):
        # Compact flat single-column figure: 3.25 in wide x 1.16 in tall
        fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.16), sharey=True)
        fig.subplots_adjust(left=0.145, right=0.985, top=0.865, bottom=0.145, wspace=0.07)

        y = np.arange(len(ROW_LABELS))
        panels = [
            ("(a) FC & Planning first", d_first),
            ("(b) FC & Planning last", d_last),
        ]

        for col, (ax, (title, vals)) in enumerate(zip(axes, panels)):
            # Highlight ACC row at the bottom
            ax.axhspan(5.52, 6.56, facecolor=COLOR_ACC_BG, edgecolor="none", zorder=0)
            ax.axhline(5.52, color="#CBD5E1", linewidth=0.65, zorder=1)

            # Vertical gridlines at -20 and +20
            for gx in (-20, 20):
                ax.axvline(gx, color=COLOR_GRID, linestyle="--", linewidth=0.55, zorder=1)
            ax.axvline(0.0, color=COLOR_ZERO, linewidth=0.85, zorder=3)

            colors = [COLOR_POS if v >= 0 else COLOR_NEG for v in vals]
            ax.barh(y, vals, height=0.68, color=colors, edgecolor="none", zorder=2)

            # Value labels right beside each bar
            for yi, v in enumerate(vals):
                is_acc = yi == len(ROW_LABELS) - 1
                fw = "bold" if is_acc else "normal"
                txt = f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}"
                if v >= 0:
                    ax.text(
                        v + 1.2, yi, txt, va="center", ha="left",
                        fontsize=5.8, fontweight=fw, color=COLOR_POS, zorder=4,
                    )
                else:
                    ax.text(
                        v - 1.2, yi, txt, va="center", ha="right",
                        fontsize=5.8, fontweight=fw, color=COLOR_NEG, zorder=4,
                    )

            ax.set_xlim(-40.5, 25.0)
            ax.set_ylim(6.56, -0.56)
            ax.set_xticks([-20, 0, 20])
            ax.set_xticklabels(["\u221220", "0", "20"], fontsize=5.8, color="#334155")
            ax.tick_params(axis="x", length=0, pad=1.8)
            ax.tick_params(axis="y", length=0, pad=2.5)
            ax.set_title(title, fontsize=6.6, fontweight="bold", color=COLOR_TEXT, pad=3.5)

            for spine in ax.spines.values():
                spine.set_visible(False)

        axes[0].set_yticks(y)
        axes[0].set_yticklabels(ROW_LABELS, fontsize=6.0, color=COLOR_TEXT)
        # Bold ACC y-tick label
        axes[0].get_yticklabels()[-1].set_fontweight("bold")

        out_pdf = FIGURES / "llama3b_task_order.pdf"
        out_png = ARTIFACT_DIR / "llama3b_task_order_v1.png"
        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved PDF: {out_pdf}")
        print(f"Saved PNG: {out_png}")


if __name__ == "__main__":
    main()
