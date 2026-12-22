"""Submit sub10k experiments (data = config `sub10k` of every hfpengmi0041/cl-* repo) for one or more models.

Parts (--parts, default all three):
  sft  single-task full SFT, one job per task (gpu)                     + its own-task eval
  cl   full-parameter continual learning, one job for all 6 stages (gpu) + 6 evals x 6 stages
  opd  full-parameter OPD continual learning, one job per stage (gpu-highmem); the teacher of stage k is this
       model's sub10k single-task SFT of task k, so `opd` needs `sft` in the same call  + 6 evals x 6 stages

Hyper-parameters are those of the 100k runs (sft_lr1e-5_cosine / cl_cosine / cl_opd_cosine): lr 1e-5, cosine to
0.1x, no warmup, total batch 128, 1 epoch, max_seq_length 2048; per-model batch-size overrides come from the sbatch
scripts as in the 100k runs (qwen4b: CL batch 2, OPD batch 2).
Small models (llama1b, qwen1.7b) start 15 min late: they share a tokenizer (and the HF datasets cache) with
llama3b / qwen4b, so their SFT jobs must not tokenise at the same moment (see sbatch_train.sh).

    python3.13 scripts/submit_sub10k.py --models llama1b qwen1.7b qwen4b --parts sft cl            # dry run
    python3.13 scripts/submit_sub10k.py --models llama1b qwen1.7b qwen4b --parts sft cl --submit
"""
import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path("/scratch/pawsey1015/pmi/llm_cl")
OUT = ROOT / "output/sub10k"
MODELS = {
    "llama1b": "meta-llama/Llama-3.2-1B",
    "llama3b": "meta-llama/Llama-3.2-3B",
    "qwen1.7b": "Qwen/Qwen3-1.7B-Base",
    "qwen4b": "Qwen/Qwen3-4B-Base",
}
DELAYED = {"llama1b", "qwen1.7b"}
TASKS = ["safety", "math", "function_call", "translation", "planning", "code"]
EXCLUDE = "nid002922,nid002140"
DATA_OVERRIDES = [
    "data.dataset.0.hf_dataset_kwargs.name=sub10k",
    "scheduler.name=cosine",
    "scheduler.min_factor=0.1",
]
EVAL_SCRIPTS = {
    "safety": "sbatch_eval_safety.sh",
    "math": "sbatch_eval_math.sh",
    "function_call": "sbatch_eval_function_call.sh",
    "translation": "sbatch_eval_translation.sh",
    "plan": "sbatch_eval_plan.sh",
    "bigcode": "sbatch_eval_bigcode.sh",
}
EVAL_OF_TASK = {"safety": "safety", "math": "math", "function_call": "function_call",
                "translation": "translation", "planning": "plan", "code": "bigcode"}


class Submitter:
    def __init__(self, submit):
        self.submit = submit
        self.rows = ["kind\tmodel\tname\tjob_id\tdepends_on\ttarget"]
        self.fake = 0

    def sbatch(self, kind, model, name, log_dir, script_args, deps=(), partition=None, begin=None, export=None):
        cmd = ["sbatch", "--parsable", f"--job-name={name}", f"--exclude={EXCLUDE}", f"--chdir={log_dir}",
               f"--output={log_dir}/%x-%j.out", f"--error={log_dir}/%x-%j.err"]
        if partition:
            cmd.append(f"--partition={partition}")
        if begin:
            cmd.append(f"--begin={begin}")
        if export:
            cmd.append(f"--export=ALL,{export}")
        if deps:
            cmd.append("--dependency=afterok:" + ":".join(deps))
        cmd += [str(a) for a in script_args]
        if self.submit:
            job_id = subprocess.check_output(cmd, universal_newlines=True).strip()
        else:
            self.fake += 1
            job_id = f"DRY{self.fake}"
            print(" ".join(cmd).replace(str(ROOT), "$R"))
        target = script_args[-1] if kind == "eval" else ""
        self.rows.append(f"{kind}\t{model}\t{name}\t{job_id}\t{','.join(deps) or '-'}\t{target}")
        return job_id

    def evals(self, model, tag, target_dir, log_dir, deps, which=EVAL_SCRIPTS):
        for ev in which:
            self.sbatch("eval", model, f"ev_{tag}_{ev}", log_dir,
                        [ROOT / "scripts/eval" / EVAL_SCRIPTS[ev], target_dir], deps, partition="gpu")


def existing_sft(sft_root, prefix):
    """The finished sub10k single-task SFT run of every task (exactly one each), as OPD teachers."""
    dirs = {}
    for task in TASKS:
        found = sorted(d for d in sft_root.glob(f"{prefix}_{task}_*")
                       if (d / "checkpoint_final/model4inference/config.json").is_file())
        if len(found) != 1:
            raise RuntimeError(f"need exactly one finished SFT run for {prefix} {task}, found {found}")
        dirs[task] = found[0]
    return dirs


MUON_ACCELERATE = ROOT / "src/llm_cl/configs/accelerate/accelerate_muon_zero2.yaml"


def submit_model(s, prefix, parts, ts, order=None, tag=None, sft_weight=0.0, optimizer="adamw", lr=1e-5):
    base = MODELS[prefix]
    begin = "now+15minutes" if prefix in DELAYED else None
    order = order or TASKS
    sft_root = OUT / "sft_full_cosine"
    if order == TASKS:
        cl_root, opd_root, run_tag = OUT / "cl_cosine", OUT / "cl_opd_cosine", ""
    else:   # task-order ablations live apart from the default-order runs
        cl_root, opd_root, run_tag = OUT / "cl_cosine_order", OUT / "cl_opd_cosine_order", f"_{tag}"
    for d in (sft_root, cl_root, opd_root):
        (d / "slurm_logs").mkdir(parents=True, exist_ok=True)

    sft_job, sft_dir = {}, {}
    if "sft" in parts:
        # output_dir fixed here so OPD teachers and evals can point at it; train.py creates the dir itself
        for task in TASKS:
            sft_dir[task] = sft_root / f"{prefix}_{task}_{ts}"
            sft_job[task] = s.sbatch(
                "sft", prefix, f"sub10k_sft_{prefix}_{task}", sft_root / "slurm_logs",
                [ROOT / "scripts/sbatch_train.sh", base, task, *DATA_OVERRIDES, f"output_dir={sft_dir[task]}"],
                begin=begin,
            )
            s.evals(prefix, f"sub10k_sft_{prefix}_{task}", sft_dir[task], sft_root / "slurm_logs",
                    [sft_job[task]], which=[EVAL_OF_TASK[task]])

    if "cl" in parts:
        # optimizer / lr ablations (as the 100k output/ablation/cl_muon_*cosine runs) get their own root
        opt_overrides, exports = [], []
        if optimizer != "adamw" or lr != 1e-5:
            lr_tag = "" if lr == 1e-5 else "_lr" + f"{lr:.0e}".replace("e-0", "e-")
            cl_root = OUT / f"cl_{optimizer}{lr_tag}_cosine{'_order' if order != TASKS else ''}"
            (cl_root / "slurm_logs").mkdir(parents=True, exist_ok=True)
            run_tag = f"_{optimizer}{lr_tag}{run_tag}"
            opt_overrides = [f"optimizer.name={optimizer}", f"optimizer.kwargs.lr={lr:g}"]
            if optimizer == "muon":
                exports.append(f"ACCELERATE_CONFIG={MUON_ACCELERATE}")
        if order != TASKS:
            exports.append("TASK_ORDER=" + " ".join(order))
        # one job runs all 6 stages; the run dir is pre-created and passed as RESUME_RUN_DIR so evals can target it
        cl_dir = cl_root / f"{prefix}{run_tag}_{ts}"
        if s.submit:
            cl_dir.mkdir(parents=True)
        cl_job = s.sbatch("cl", prefix, f"sub10k_cl{run_tag}_{prefix}", cl_root / "slurm_logs",
                          [ROOT / "scripts/sbatch_cl.sh", base, cl_dir, *DATA_OVERRIDES, *opt_overrides], begin=begin,
                          export=",".join(exports) or None)
        for i, task in enumerate(order):
            s.evals(prefix, f"sub10k_cl{run_tag}_{prefix}_s{i + 1}", cl_dir / f"{i + 1:02d}_{task}",
                    cl_root / "slurm_logs", [cl_job])

    if "opd" in parts:
        if "sft" not in parts:   # reuse the finished sub10k SFT runs as teachers
            sft_dir = existing_sft(sft_root, prefix)
        w_tag = f"_sftw{sft_weight:g}" if sft_weight > 0 else ""
        opd_dir = opd_root / f"{prefix}_opd{w_tag}{run_tag}_{ts}"
        if s.submit:
            opd_dir.mkdir(parents=True)
        prev_dir, prev_job = "none", None
        for i, task in enumerate(order):
            stage_dir = opd_dir / f"{i + 1:02d}_{task}"   # train_opd.py creates it
            teacher = sft_dir[task] / "checkpoint_final/model4inference"
            deps = ([sft_job[task]] if task in sft_job else []) + ([prev_job] if prev_job else [])
            extra = ["data.dataset.0.hf_dataset_kwargs.name=sub10k"]
            if sft_weight > 0:
                extra.append(f"opd.sft_weight={sft_weight:g}")
            job = s.sbatch("opd", prefix, f"sub10k_opd{w_tag}{run_tag}_{prefix}_s{i + 1}_{task[:4]}",
                           opd_root / "slurm_logs",
                           [ROOT / "scripts/sbatch_cl_opd_stage.sh", "full", base, task, stage_dir, prev_dir, teacher,
                            *extra],
                           deps)
            s.evals(prefix, f"sub10k_opd{w_tag}{run_tag}_{prefix}_s{i + 1}", stage_dir, opd_root / "slurm_logs", [job])
            prev_dir, prev_job = stage_dir, job


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, choices=list(MODELS))
    p.add_argument("--parts", nargs="+", default=["sft", "cl", "opd"], choices=["sft", "cl", "opd"])
    p.add_argument("--order", nargs=6, choices=TASKS, default=None,
                   help="training order of the 6 tasks for cl / opd (default: " + " ".join(TASKS) + ")")
    p.add_argument("--tag", default=None, help="run-name tag for a non-default order, e.g. swap_math_code")
    p.add_argument("--opd-sft-weight", type=float, nargs="+", default=[0.0],
                   help="OPD loss = RevKL + w * SFT CE on the reference answer; one OPD run per value (default 0)")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"], help="optimizer for the cl part")
    p.add_argument("--lr", type=float, nargs="+", default=[1e-5], help="lr(s) for the cl part; one run per value")
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    if args.order is not None:
        if sorted(args.order) != sorted(TASKS):
            p.error("--order must be a permutation of the 6 tasks")
        if args.order != TASKS and not args.tag:
            p.error("--tag is required with a non-default --order")

    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    s = Submitter(args.submit)
    for prefix in args.models:
        if "sft" in args.parts:
            submit_model(s, prefix, ["sft"], ts, args.order, args.tag)
        if "cl" in args.parts:
            for lr in args.lr:
                submit_model(s, prefix, ["cl"], ts, args.order, args.tag, optimizer=args.optimizer, lr=lr)
        if "opd" in args.parts:
            for w in args.opd_sft_weight:
                submit_model(s, prefix, [x for x in args.parts if x != "cl"], ts, args.order, args.tag, w)


    if args.submit:
        tag = f"_{args.tag}" if args.tag and args.order not in (None, TASKS) else ""
        manifest = OUT / f"submitted_{'_'.join(args.models)}{tag}_{ts}.tsv"
        manifest.write_text("\n".join(s.rows) + "\n")
        print(f"manifest: {manifest}")
    counts = {}
    for r in s.rows[1:]:
        kind, model = r.split("\t")[:2]
        counts[(model, kind)] = counts.get((model, kind), 0) + 1
    print(("submitted: " if args.submit else "dry run: ") + str(counts))


if __name__ == "__main__":
    main()
