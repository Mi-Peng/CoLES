"""ACC and rBWT of continual learning vs replay data ratio, on twin y-axes.

x: replay ratio (0, 0.01%, 0.1%, 1%; evenly spaced). Left axis: final ACC (solid lines, filled
markers). Right axis: rBWT relative to the score right after learning each task (dashed lines,
hollow markers). Full and LoRA in different colours. Ratio 0 is the plain SeqSFT run (cl_cosine /
cl_shared_lora_cosine); the others are cl_replay / cl_lora_replay. Same lr / cosine schedule throughout.
Metrics come from output/cl_metrics.py (task scores of output/cl_matrix.py).

Run: cd /tmp && python -I /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation/plot/plot_replay_dual_axis.py [MODEL ...]
Output: replay_dual_axis_<model>.pdf next to this file.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")
_spec = importlib.util.spec_from_file_location("cl_metrics", OUT / "cl_metrics.py")
cl_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl_metrics)
cm = cl_metrics.cl_matrix

RATIOS = [("0", "0"), ("0.0001", "0.01%"), ("0.001", "0.1%"), ("0.01", "1%")]
NAMES = {"llama1b": "Llama-3.2-1B", "llama3b": "Llama-3.2-3B", "qwen1.7b": "Qwen3-1.7B", "qwen4b": "Qwen3-4B"}
# method -> (label, colour, no-replay folder, replay folder, run-name infix)
METHODS = {"full": ("Full", "#2563eb", "cl_cosine", "cl_replay", ""),
           "lora": ("LoRA", "#dc2626", "cl_shared_lora_cosine", "cl_lora_replay", "_lora")}


def run_dir(model, method, ratio):
    _, _, plain, replay, infix = METHODS[method]
    pattern = f"{plain}/{model}{infix}_2026*" if ratio == "0" else f"{replay}/{model}{infix}_replay{ratio}_*"
    runs = sorted(OUT.glob(pattern))
    if len(runs) != 1:
        raise RuntimeError(f"expected one run for {pattern}, found {runs}")
    return runs[0]


def acc_rbwt(run):
    base = [cm.score(OUT / "pretrain" / run.name.split("_")[0], t) for t in cl_metrics.ORDER]
    stages = sorted(s for s in run.glob("0*") if "incomplete" not in s.name)
    R = [[cm.score(s, t) for t in cl_metrics.ORDER] for s in stages]
    _, summary = cl_metrics.metrics(base, R)
    return sum(R[-1]) / len(R[-1]), summary["rbwt_learned"]


def plot(model):
    xs = range(len(RATIOS))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False}):
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        for method, (label, color, *_) in METHODS.items():
            vals = [acc_rbwt(run_dir(model, method, r)) for r, _ in RATIOS]
            acc, rbwt = [v[0] for v in vals], [v[1] for v in vals]
            print(f"{model} {label}: ACC " + " ".join(f"{a:.2f}" for a in acc)
                  + " | rBWT " + " ".join(f"{b:+.1f}" for b in rbwt))
            ax.plot(xs, acc, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=3)
            ax2.plot(xs, rbwt, color=color, lw=1.8, ls="--", marker="s", ms=6.5, mfc="white",
                     mec=color, mew=1.5, zorder=3)
        ax2.axhline(0, color="#9ca3af", lw=0.8, ls=":", zorder=1)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([lab for _, lab in RATIOS])
        ax.set_xlim(-0.3, len(RATIOS) - 0.7)
        ax.set_xlabel("Replay data ratio")
        ax.set_ylabel("ACC (solid)")
        ax2.set_ylabel("rBWT % (dashed)")
        ax.grid(axis="y", color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(NAMES[model], fontweight="bold")
        handles = [Line2D([], [], color=c, lw=2, label=l) for l, c, *_ in METHODS.values()]
        handles += [Line2D([], [], color="#4b5563", lw=2, marker="o", ms=6, mec="white", label="ACC"),
                    Line2D([], [], color="#4b5563", lw=1.8, ls="--", marker="s", ms=6, mfc="white",
                           mec="#4b5563", label="rBWT")]
        ax.legend(handles=handles, loc="lower right", ncol=2, frameon=False, fontsize=9)
        fig.tight_layout()
        path = HERE / f"replay_dual_axis_{model}.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    print("Saved", path)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["llama1b"]:
        plot(m)
