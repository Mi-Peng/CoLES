"""Submit missing length-normalized-plasticity probes for Llama-1B, Qwen-1.7B, and Qwen-4B.

Packs the 132 missing (checkpoint, task) probes into 64 balanced ~25-55 min single-GPU Slurm jobs:
  - For each full 6-task checkpoint (20 checkpoints):
      1. math
      2. translation
      3. function_call + safety + planning + code
  - For each model's Single-Task SFT diagonal probes (Qwen-1.7B & Qwen-4B):
      1. math + translation
      2. function_call + safety + planning + code

Usage:
    python3 scripts/submit_lnp.py --dry-run
    python3 scripts/submit_lnp.py
"""

import argparse
import glob
import subprocess
from pathlib import Path

ROOT = Path("/scratch/pawsey1015/pmi/llm_cl")
OUT = ROOT / "output"
SBATCH_SCRIPT = ROOT / "scripts" / "sbatch_lnp_batch.sh"
LOG_DIR = OUT / "slurm_logs_grad_norm"

ORDER = ["safety", "math", "function_call", "translation", "planning", "code"]
STAGES = ["01_safety", "02_math", "03_function_call", "04_translation", "05_planning", "06_code"]

MODELS = [
    dict(
        prefix="llama1b",
        hf_id="meta-llama/Llama-3.2-1B",
        cl_dir=OUT / "cl_cosine" / "llama1b_2026-11-23_18-53-52",
    ),
    dict(
        prefix="qwen1.7b",
        hf_id="Qwen/Qwen3-1.7B-Base",
        cl_dir=OUT / "cl_cosine" / "qwen1.7b_2026-11-25_18-20-54",
    ),
    dict(
        prefix="qwen4b",
        hf_id="Qwen/Qwen3-4B-Base",
        cl_dir=OUT / "cl_cosine" / "qwen4b_2026-11-25_18-20-54",
    ),
]


def needs_probe(ablation_dir: Path, task: str) -> bool:
    return not (ablation_dir / f"grad_norm_{task}.summary.json").exists()


def build_jobs():
    jobs = []  # list of (job_name, [(model_arg, task, out_jsonl), ...])

    for cfg in MODELS:
        pfx = cfg["prefix"]
        short = pfx.replace("llama", "l").replace("qwen", "q").replace(".", "")

        # 1. Base pretrained checkpoint (6 tasks)
        base_abl = OUT / "pretrain" / pfx / "ablation"
        for grp_tag, grp_tasks in [
            ("math", ["math"]),
            ("trans", ["translation"]),
            ("rest", ["function_call", "safety", "planning", "code"]),
        ]:
            triples = [
                (cfg["hf_id"], t, str(base_abl / f"grad_norm_{t}.jsonl"))
                for t in grp_tasks
                if needs_probe(base_abl, t)
            ]
            if triples:
                jobs.append((f"gn_{short}_base_{grp_tag}", triples))

        # 2. Continual Learning seqFull stages T1..T6 (6 tasks each)
        for st in STAGES:
            st_dir = cfg["cl_dir"] / st
            ckpt = st_dir / "checkpoint_final" / "model4inference"
            if not ckpt.is_dir():
                raise FileNotFoundError(f"Missing CL checkpoint: {ckpt}")
            abl = st_dir / "ablation"
            st_num = st.split("_")[0]
            for grp_tag, grp_tasks in [
                ("math", ["math"]),
                ("trans", ["translation"]),
                ("rest", ["function_call", "safety", "planning", "code"]),
            ]:
                triples = [
                    (str(ckpt), t, str(abl / f"grad_norm_{t}.jsonl"))
                    for t in grp_tasks
                    if needs_probe(abl, t)
                ]
                if triples:
                    jobs.append((f"gn_{short}_t{st_num}_{grp_tag}", triples))

        # 3. Single-Task SFT checkpoints (diagonal task only)
        sft_root = OUT / "sft" / "full" / "sft_lr1e-5_cosine"
        sft_map = {}
        for t in ORDER:
            matches = sorted(glob.glob(str(sft_root / f"{pfx}_{t}_*")))
            if not matches:
                raise FileNotFoundError(f"Missing SFT dir for {pfx} {t}")
            sft_dir = Path(matches[-1])
            ckpt = sft_dir / "checkpoint_final" / "model4inference"
            if not ckpt.is_dir():
                raise FileNotFoundError(f"Missing SFT checkpoint: {ckpt}")
            sft_map[t] = (ckpt, sft_dir / "ablation")

        for grp_tag, grp_tasks in [
            ("mt", ["math", "translation"]),
            ("rest", ["function_call", "safety", "planning", "code"]),
        ]:
            triples = [
                (str(sft_map[t][0]), t, str(sft_map[t][1] / f"grad_norm_{t}.jsonl"))
                for t in grp_tasks
                if needs_probe(sft_map[t][1], t)
            ]
            if triples:
                jobs.append((f"gn_{short}_sft_{grp_tag}", triples))

    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    total_probes = sum(len(t) for _, t in jobs)
    print(f"Prepared {len(jobs)} Slurm jobs covering {total_probes} (checkpoint, task) probes.")

    submitted = []
    for jname, triples in jobs:
        flat_args = [x for triple in triples for x in triple]
        cmd = ["sbatch", "--parsable", f"--job-name={jname}", str(SBATCH_SCRIPT), *flat_args]
        if args.dry_run:
            tasks_desc = ",".join(t[1] for t in triples)
            print(f"  [DRY-RUN] {jname:22s} -> {len(triples)} probe(s): [{tasks_desc}]")
        else:
            res = subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            jid = res.stdout.strip()
            submitted.append((jid, jname, len(triples)))
            print(f"  Submitted {jid} ({jname}, {len(triples)} probes)")

    if submitted:
        print(f"\nSuccessfully submitted {len(submitted)} jobs ({submitted[0][0]} .. {submitted[-1][0]}).")


if __name__ == "__main__":
    main()
