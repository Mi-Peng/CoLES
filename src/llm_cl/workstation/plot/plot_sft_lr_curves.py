"""Single-task SFT score vs learning rate, Full vs LoRA, one panel per model x task
(rows: Llama-3.2-1B, Llama-3.2-3B, Qwen3-1.7B-Base, Qwen3-4B-Base).

Constant-schedule runs from output/sft/{full,lora}/sft[_lora]_lr<lr>. LoRA learning rates are 10x the
Full ones, so both methods share one x-axis, the swept learning rates evenly spaced (tick labels: Full lr
over LoRA lr). Llama has
three learning rates per method, Qwen five. Hollow markers are cosine-schedule runs (Llama: 1e-5 /
1e-4; Qwen: also 5e-6 / 5e-5). The base-model score is printed in each panel (y-axes fit the SFT
scores only). Task scores are the CL-matrix definitions (output/cl_matrix.py).

Run: cd /tmp && python -I /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation/plot/plot_sft_lr_curves.py
Output: sft_lr_curves.pdf next to this file.
"""
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cl_matrix = _load("cl_matrix", OUT / "cl_matrix.py")
lr_table = _load("lr_table", OUT / "lr_comparison_table.py")

MODELS = [("llama1b", "Llama-3.2-1B"), ("llama3b", "Llama-3.2-3B"),
          ("qwen1.7b", "Qwen3-1.7B"), ("qwen4b", "Qwen3-4B")]
TASKS = [("safety", "Safety"), ("math", "Math"), ("function_call", "Func. call"),
         ("translation", "Translation"), ("planning", "Planning"), ("code", "Code")]
# Full learning rates swept per model family (constant schedule) and those also run with cosine.
# LoRA used 10x each of these.
LRS = {"llama": ["5e-6", "1e-5", "2e-5"], "qwen": ["1e-6", "3e-6", "5e-6", "1e-5", "2e-5"]}
COSINE_LRS = {"llama": ["1e-5"], "qwen": ["5e-6", "1e-5"]}
ALL_LRS = LRS["qwen"]
# method -> (label, colour, folder for a Full lr)
METHODS = {
    "full": ("Full", "#2a78d6", lambda lr, sfx="": f"sft_lr{lr}{sfx}"),
    "lora": ("LoRA", "#eb6834", lambda lr, sfx="": f"sft_lora_lr{float(lr) * 10:.0e}".replace("e-0", "e-") + sfx),
}


def family(model):
    return "llama" if model.startswith("llama") else "qwen"


def score(folder, model, task):
    return cl_matrix.score(Path(lr_table.run_dir(folder, model, task)), task)


def main(save_path=HERE / "sft_lr_curves.pdf"):
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }):
        fig, axes = plt.subplots(len(MODELS), len(TASKS), figsize=(15, 10), layout="constrained")
        pos = {lr: i for i, lr in enumerate(ALL_LRS)}   # evenly spaced: 3e-6 and 5e-6 collide on a log axis
        xlabels = [f"{lr}\n{float(lr) * 10:.0e}".replace("e-0", "e-") for lr in ALL_LRS]
        for r, (model, model_name) in enumerate(MODELS):
            fam = family(model)
            for c, (task, task_name) in enumerate(TASKS):
                ax = axes[r, c]
                base = cl_matrix.score(OUT / "pretrain" / model, task)
                # base score as text, not a line: a line would stretch the y-axis and flatten the lr effect
                ax.text(0.97, 0.04, f"base {base:.1f}", transform=ax.transAxes, fontsize=8.5,
                        color="#6B7280", ha="right")
                for method, (label, color, folder) in METHODS.items():
                    xs = [pos[lr] for lr in LRS[fam]]
                    ys = [score(folder(lr), model, task) for lr in LRS[fam]]
                    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7,
                            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
                    for lr in COSINE_LRS[fam]:
                        ax.plot(pos[lr], score(folder(lr, "_cosine"), model, task), linestyle="none",
                                marker="o", markersize=8, markerfacecolor="white", markeredgecolor=color,
                                markeredgewidth=1.8, zorder=4)
                    print(f"{model} {task} {method}: " + " ".join(f"{y:.2f}" for y in ys))
                ax.set_xticks(range(len(ALL_LRS)))
                ax.set_xticklabels(xlabels if r == len(MODELS) - 1 else [""] * len(ALL_LRS), fontsize=8.5)
                ax.set_xlim(-0.4, len(ALL_LRS) - 0.6)
                ax.margins(y=0.18)
                ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
                if r == 0:
                    ax.set_title(task_name, fontweight="bold")
                if c == 0:
                    ax.set_ylabel(f"{model_name}\nscore", fontweight="bold")
        fig.supxlabel("Learning rate (top: Full, bottom: LoRA)", fontsize=10)
        handles = [Line2D([], [], color=m[1], linewidth=2, marker="o", markeredgecolor="white", label=m[0])
                   for m in METHODS.values()]
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                              markeredgecolor="#4B5563", markeredgewidth=1.8, markersize=8,
                              label="cosine schedule"))
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
