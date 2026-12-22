"""Backward transfer and forgetting for continual-learning runs, in three variants.

Notation: R[l][i] = score on task i after training stage l (rows of cl_matrix.py, task scores as
defined there), T = 6 stages, b[i] = base-model score. Averages are over the first T-1 tasks (the
last task cannot be forgotten). max_i = max over stages l = i .. T-1 of R[l][i].

    absolute      BWT = mean_i (R[T][i] - R[i][i])
                  AF  = mean_i (max_i - R[T][i])
    rel. learned  BWT = mean_i (R[T][i] - R[i][i]) / R[i][i]
                  AF  = mean_i (max_i - R[T][i]) / max_i
    rel. base     BWT = mean_i (R[T][i] - R[i][i]) / (R[i][i] - b[i])
                  AF  = mean_i (max_i - R[T][i]) / (max_i - b[i])

Relative values are in percent. Negative AF (a task ending above its best earlier score) is kept.

Run: cd /tmp && python -I /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation/metrics/cl_metrics.py CL_RUN_DIR [...]
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cl_matrix", Path(__file__).with_name("cl_matrix.py"))
cl_matrix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl_matrix)
ORDER = cl_matrix.ORDER


def load(run):
    run = Path(run).resolve()
    prefix = run.name.split("_")[0]
    base = [cl_matrix.score(cl_matrix.OUT / "pretrain" / prefix, t) for t in ORDER]
    stages = sorted(run.glob("0*"))
    R = [[cl_matrix.score(s, t) for t in ORDER] for s in stages]
    if len(R) != len(ORDER) or any(v is None for row in R for v in row):
        raise ValueError(f"{run}: matrix incomplete")
    return base, R


def metrics(base, R):
    T = len(R)
    per_task = []
    for i in range(T - 1):
        last, learned = R[T - 1][i], R[i][i]
        best = max(R[l][i] for l in range(i, T - 1))
        per_task.append({
            "task": ORDER[i], "base": base[i], "learned": learned, "best": best, "final": last,
            "bwt": last - learned, "af": best - last,
            "rbwt_learned": (last - learned) / learned * 100,
            "raf_learned": (best - last) / best * 100,
            "rbwt_base": (last - learned) / (learned - base[i]) * 100,
            "raf_base": (best - last) / (best - base[i]) * 100,
            "gain": learned - base[i],
        })
    keys = ["bwt", "af", "rbwt_learned", "raf_learned", "rbwt_base", "raf_base"]
    summary = {k: sum(p[k] for p in per_task) / len(per_task) for k in keys}
    return per_task, summary


if __name__ == "__main__":
    for run in sys.argv[1:]:
        per_task, summary = metrics(*load(run))
        name = "/".join(Path(run).resolve().parts[-2:])
        print(f"### {name}")
        print("| task | base | learned R_ii | best | final R_T,i | BWT | AF | rel.BWT(learned)% | rel.AF(learned)% | rel.BWT(base)% | rel.AF(base)% |")
        print("|---|" + "---|" * 10)
        for p in per_task:
            flag = " ⚠" if p["gain"] < 5 else ""
            print(f"| {p['task']}{flag} | {p['base']:.2f} | {p['learned']:.2f} | {p['best']:.2f} | {p['final']:.2f} | "
                  f"{p['bwt']:+.2f} | {p['af']:.2f} | {p['rbwt_learned']:+.1f} | {p['raf_learned']:.1f} | "
                  f"{p['rbwt_base']:+.1f} | {p['raf_base']:.1f} |")
        s = summary
        print(f"| **mean** | | | | | **{s['bwt']:+.2f}** | **{s['af']:.2f}** | **{s['rbwt_learned']:+.1f}** | "
              f"**{s['raf_learned']:.1f}** | **{s['rbwt_base']:+.1f}** | **{s['raf_base']:.1f}** |")
        print()
