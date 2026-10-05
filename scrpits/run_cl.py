import os
import sys
import shutil
import subprocess
from pathlib import Path


OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output/cl"))
NUM_GPUS = os.getenv("NUM_GPUS", "1")

TRAIN_ACCELERATE = ...
EVAL_ACCELERATE = ...

TRAIN_CONFIGS = [
    ("math", "math"),
    
]

EVAL_TASKS = {
    "math": ["gsm8k"],
    "code": ["humaneval", "mbpp", "humaneval_plus", "mbpp_plus"],
    "medical": [],
    "law": [],
}

def run_cmd(cmd_list, desc=""):
    print(f"\n{'='*20} {desc} {'='*20}", flush=True)
    print("Execuing:", " ".join(str(x) for x in cmd_list), flush=True)
    subprocess.run(cmd_list, check=True)

def train_one_task(
    task, config,
    this_task_final_ckpt, 
    pre_task_final_ckpt,
    train_extra_args,
):
    current_output_dir = OUTPUT_DIR / task
    this_task_final_ckpt = current_output_dir / "checkpoint_final" / "model4inference"
    if this_task_final_ckpt.exists():
        print(f"\n[Train Skip] Task {task} already completed. Using ckpt: {this_task_final_ckpt}", flush=True)
    else:
        train_cmd = [
            f"{TRAIN_ACCELERATE}", "launch",
            "--mixed_precision", "bf16",
            "--num_machines", "1",
            "--num_processes", str(NUM_GPUS),
            "--dynamo_backend", "no",
        ]
        train_cmd += [
            "/scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train.py",
            "--config-name", f"{config}",
            f"num_gpus={NUM_GPUS}",
            f"output_dir={current_output_dir}",
        ]
        if pre_task_final_ckpt is not None:
            train_cmd.append(f"model.name_or_path={prev_model_path}")
        train_cmd.extend(train_extra_args)
        run_cmd(train_cmd, f"Training Task:{task},using Config:{config}")
    return this_task_final_ckpt

def main():
    train_extra_args = sys.argv[1:]

    for (task, config) in TRAIN_CONFIGS:
        
        # Train

        # Eval
