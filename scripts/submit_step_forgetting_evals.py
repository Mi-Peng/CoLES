"""Evaluate the earlier tasks at every step checkpoint of a seq-full CL run (the strict lower triangle:
at a checkpoint inside stage k, only the tasks of stages 1..k-1 are evaluated).

Each eval writes into the checkpoint dir itself (<stage>/checkpoint_stepN/<task>/...), so
src/llm_cl/workstation/metrics/cl_matrix.py's score(<stage>/checkpoint_stepN, task) reads it like a stage dir.

    python3.13 scripts/submit_step_forgetting_evals.py output/cl_cosine/llama3b_2026-11-23_18-39-03            # dry run
    python3.13 scripts/submit_step_forgetting_evals.py output/cl_cosine/llama3b_2026-11-23_18-39-03 --submit
"""
import argparse
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/scratch/pawsey1015/pmi/llm_cl")
EXCLUDE = "nid002922,nid002140"
EVAL_OF_TASK = {"safety": "safety", "math": "math", "function_call": "function_call",
                "translation": "translation", "planning": "plan", "code": "bigcode"}
# what each eval writes under the target dir; an existing one means it was already evaluated
DONE_MARK = {"safety": "safety", "math": "math", "function_call": "function_call",
             "translation": "translation", "plan": "plan", "bigcode": "code"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    run = args.run.resolve()
    stages = sorted(d for d in run.glob("0[1-6]_*") if re.fullmatch(r"0[1-6]_[a-z_]+", d.name))
    tasks = [d.name[3:] for d in stages]
    log_dir = run.parent / "step_evals" / run.name
    log_dir.mkdir(parents=True, exist_ok=True)
    rows = ["job_id\teval\tcheckpoint"]
    for k, stage in enumerate(stages):
        ckpts = sorted(stage.glob("checkpoint_step*"), key=lambda c: int(c.name.split("step")[1]))
        for ckpt in ckpts:
            model = ckpt / "model4inference"
            if not (model / "config.json").is_file():
                raise FileNotFoundError(model)
            for prev in tasks[:k]:
                ev = EVAL_OF_TASK[prev]
                if (ckpt / DONE_MARK[ev]).exists():
                    print(f"skip (exists): {ckpt.relative_to(run)} {ev}")
                    continue
                name = f"evstep_{run.name.split('_')[0]}_{stage.name[:2]}_{ckpt.name.replace('checkpoint_', '')}_{ev}"
                cmd = ["sbatch", "--parsable", "--partition=gpu", f"--exclude={EXCLUDE}", f"--job-name={name}",
                       f"--chdir={log_dir}", f"--output={log_dir}/%x-%j.out", f"--error={log_dir}/%x-%j.err",
                       str(ROOT / "scripts/eval" / f"sbatch_eval_{ev}.sh"), str(ckpt), str(model)]
                job = subprocess.check_output(cmd, universal_newlines=True).strip() if args.submit else "DRY"
                rows.append(f"{job}\t{ev}\t{ckpt.relative_to(run)}")
    if args.submit:
        manifest = log_dir / f"submitted_{time.strftime('%Y-%m-%d_%H-%M-%S')}.tsv"
        manifest.write_text("\n".join(rows) + "\n")
        print(f"manifest: {manifest}")
    counts = {}
    for r in rows[1:]:
        counts[r.split("\t")[1]] = counts.get(r.split("\t")[1], 0) + 1
    print(("submitted " if args.submit else "dry run ") + f"{len(rows) - 1} evals: {counts}")


if __name__ == "__main__":
    main()
