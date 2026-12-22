"""Continual-learning score matrix: rows = model after each stage (plus Base), columns = tasks.

Task scores use the definitions of workstation/plot/plot_sft_dumbbell.py:
    Math = mean(GSM8K, MATH); Translation = BLEU; Function calling = F1(Calling, Abstention);
    Code = BigCodeBench Pass@1; Safety = F1(pooled DNA+XSTest RR, 1-ORR); Planning = mean(PlanBench, more blocks)
A cell whose eval has no result yet is left empty. The cell of the task just trained (the diagonal)
is in bold.

Run: cd /tmp && python -I /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation/metrics/cl_matrix.py CL_RUN_DIR [CL_RUN_DIR ...]
e.g. output/cl_shared_lora_cosine/llama1b_lora_2026-11-23_18-53-52
"""
import importlib.util
import re
import sys
from pathlib import Path

OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")
_spec = importlib.util.spec_from_file_location(
    "dumbbell", "/scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation/plot/plot_sft_dumbbell.py")
dumbbell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dumbbell)

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]   # training order


def score(run_dir, task):
    try:
        metrics = dumbbell.READERS[task](run_dir)
    except (IndexError, FileNotFoundError, KeyError):
        return None
    combine = dumbbell.COMBINE.get(task)
    return float(combine(*metrics)) if combine else sum(metrics) / len(metrics)


def matrix(run):
    run = Path(run).resolve()
    prefix = re.match(r"(llama1b|llama3b|qwen1\.7b|qwen4b)", run.name).group(1)
    print(f"### {run.parent.name}/{run.name}")
    print("| 训练到 | " + " | ".join(ORDER) + " |")
    print("|---|" + "---|" * len(ORDER))
    rows = [("Base", OUT / "pretrain" / prefix)] + [(s.name, s) for s in sorted(run.glob("0*"))]
    for name, path in rows:
        cells = []
        for task in ORDER:
            v = score(path, task)
            cell = "" if v is None else f"{v:.2f}"
            if cell and name.endswith(task):
                cell = f"**{cell}**"
            cells.append(cell)
        print(f"| {name} | " + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    for run in sys.argv[1:]:
        matrix(run)
