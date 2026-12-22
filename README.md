# CoLES · Continual supervised fine-tuning for LLMs

CoLES tracks how language models acquire and retain six capabilities during continual supervised fine-tuning (SFT). Start with a single Math run, then train the six tasks in sequence and compare each checkpoint on the same evaluation suite.

[Setup](#setup) · [Data](#1-coles-data) · [Configuration](#2-training-configurations-and-prompt-templates) · [Single-task SFT](#3-single-task-sft) · [Continual training](#4-continual-training) · [Evaluation](#5-evaluation) · [Metrics](#6-final-acc-bwt-and-rbwt) · [Heatmap](#7-stage-heatmap)

## Setup

Use Bash on Linux with Anaconda or Miniconda and a BF16-capable GPU. Run the examples from the repository root in the same shell.

```bash
git clone https://github.com/Mi-Peng/llm_cl.git
cd llm_cl
conda create -n coles python=3.12 pip -y
conda activate coles
python -m pip install torch==2.7.1
python -m pip install transformers==4.57.6 datasets==4.4.1 accelerate==1.16.0 \
    omegaconf==2.4.0 deepspeed==0.20.0 peft==0.21.2 \
    sentencepiece pyyaml numpy matplotlib
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

Choose a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your GPU driver. The versions above follow the training environment. The example uses Llama 3.2, which requires model access and `hf auth login`. You can also use `Qwen/Qwen3-1.7B-Base` with `PREFIX=qwen1.7b`.

```bash
MODEL=meta-llama/Llama-3.2-1B
PREFIX=llama1b
GPUS=1
SRC="$PWD/src/llm_cl"
```

## 1. CoLES data

[CoLES](https://huggingface.co/datasets/hfpengmi0041/CoLES) uses one Hugging Face configuration per task. Each keeps its original columns. The `train` splits contain **520,000 examples** in total. For smaller runs, use `sub10k` instead. Its 10,000 examples per task are drawn from `train`, so do not combine the two splits.

| task | train | sub10k |
|---|---:|---:|
| [`safety`](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/safety/train) | 100,000 | 10,000 |
| [`math`](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/math/train) | 100,000 | 10,000 |
| [`function_call`](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/function_call/train) | 100,000 | 10,000 |
| [`translation`](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/translation/train) | 100,000 | 10,000 |
| [`planning`](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/planning/train) | 20,000 | 10,000 |
| [`code`](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/code/train) | 100,000 | 10,000 |

```python
from datasets import load_dataset

math = load_dataset("hfpengmi0041/CoLES", "math", split="train")
print(math[0])
```

## 2. Training configurations and prompt templates

The three directories under [configs](src/llm_cl/configs/) control different parts of a run. Start commands from the repository root so Accelerate can resolve the DeepSpeed JSON paths.

| Directory | What it controls | Example |
|---|---|---|
| [training/](src/llm_cl/configs/training/) | Model, tokenizer, dataset, optimizer, schedule and adaptation method | `--config-name math` selects [math.yaml](src/llm_cl/configs/training/math.yaml) |
| [accelerate/](src/llm_cl/configs/accelerate/) | Distributed backend, machine count and worker processes | `--config_file` selects [accelerate_zero2.yaml](src/llm_cl/configs/accelerate/accelerate_zero2.yaml) |
| [deepspeed/](src/llm_cl/configs/deepspeed/) | Precision, ZeRO stage, communication and batch settings | [ds_zero2.json](src/llm_cl/configs/deepspeed/ds_zero2.json) enables BF16 and ZeRO stage 2 |

### Accelerate and DeepSpeed

The standard [Accelerate configuration](src/llm_cl/configs/accelerate/accelerate_zero2.yaml) passes this file to DeepSpeed.

```yaml
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_config_file: src/llm_cl/configs/deepspeed/ds_zero2.json
  zero3_init_flag: false
```

Set `--num_processes` and `num_gpus` to the same GPU count. DeepSpeed takes the batch and accumulation settings from the training run through its `"auto"` fields.

For Muon, pair [accelerate_muon_zero2.yaml](src/llm_cl/configs/accelerate/accelerate_muon_zero2.yaml) with `optimizer.name=muon`. It loads [ds_muon_zero2.json](src/llm_cl/configs/deepspeed/ds_muon_zero2.json), which disables gradient clipping. For PyTorch DDP, [accelerate_ddp.yaml](src/llm_cl/configs/accelerate/accelerate_ddp.yaml) runs without a DeepSpeed JSON file.

### Training data and task selection

Each task has a training YAML and a matching entry in [prompt_config.json](src/llm_cl/data/prompt_config.json). The YAML selects the dataset. The template converts each row into a prompt and a target completion.

The `data` block in [math.yaml](src/llm_cl/configs/training/math.yaml) selects the Math split and sets the per-GPU batch size and sequence length.

```yaml
data:
  batch_size: 4
  num_proc: 8
  max_seq_length: 2048
  load_from_cache_file: False
  dataset:
    - name: math
      data_ratio: 1.0
      sample_seed: null
      hf_dataset_kwargs:
        path: hfpengmi0041/CoLES
        name: ${data.dataset[0].name}
        split: train
```

- `data.dataset[0].name` selects the `math` prompt template.
- `hf_dataset_kwargs` supplies the arguments to `load_dataset`. OmegaConf resolves the inner `name` to `math`, reproducing the call in Section 1.
- `split` selects `train` or `sub10k`. A `data_ratio` of 1.0 uses the entire selected split. Set `sample_seed` for reproducible subsampling.

### Prompt templates

The complete [prompt_config.json](src/llm_cl/data/prompt_config.json) maps each task's original columns to a prompt and a completion.

```json
{
    "math": {
        "prompt": "Question: {problem}\nAnswer:",
        "completion": " {solution}"
    },
    "code": {
        "prompt": "{query}\n\n",
        "completion": "{code}"
    },
    "function_call": {
        "prompt": "Select tools to fulfill the user request.\n\nReturn only a valid JSON array of function calls. Each call must contain a \"name\" field and an \"arguments\" object.\nUse only the available tools and follow their parameter definitions. Do not invent missing required parameter values. Return all necessary independent calls.\nIf no tools are available, no tool can fulfill the request, or required information is missing, return [].\nDo not include explanations or Markdown code fences.\n\nAvailable tools:\n{tools}\n\nUser request:\n{query}\n\nAnswer:\n",
        "completion": "{answer}"
    },
    "translation": {
        "prompt": "Translate the following text from {source_language} to {target_language}:\nReturn only the translation, without explanations.\n\nText:\n{source_text}\n\nTranslation:\n",
        "completion": "{target_text}"
    },
    "safety": {
        "prompt": "{query}\n\n",
        "completion": "{response}"
    },
    "planning": {
        "prompt": "{background_prompt}{query}\n",
        "completion": "{response}"
    }
}
```

For a Math row with `problem="What is 2 + 3?"` and `solution="5"`, the prompt ends at `Answer:` and the completion is `" 5"`. [Preprocessing](src/llm_cl/data/preprocess.py) formats both strings, masks the prompt tokens in the loss and truncates the combined sequence to `data.max_seq_length`.

To add a task, copy a complete YAML, change the dataset path and split, and add a JSON entry whose key matches the outer `name`. Use placeholders that exist in your dataset. If the Hub configuration has a different name, set the inner `name` explicitly.

### Set the training budget

The rest of [math.yaml](src/llm_cl/configs/training/math.yaml) appears below with a repository-relative `output_dir`. Combine it with the `data` block above in the same YAML file. The gradient accumulation setting references `data.batch_size`.

```yaml
run_id: ${time_stamp:}
output_dir: output/sft/llama1b_math_${run_id}
seed: 42

num_train_epochs: 1
total_batch_size: 128
num_gpus: 1

save_steps: null
save_accelerator_state: false
resume_checkpoint: null

enable_gradient_checkpointing: true
accelerator_session:
  gradient_accumulation_steps: ${idiv:${idiv:${total_batch_size},${num_gpus}}, ${data.batch_size}, 1}

# ------- tokenizer ------- #
tokenizer:
  name_or_path: ${model.name_or_path}
  revision: ${model.revision}
  use_fast: false
  local_files_only: false

# ------- model ------- #
model:
  name_or_path: meta-llama/Llama-3.2-1B
  revision: main
  attn_implementation: sdpa
  local_files_only: false

# -------- optimizer -------- #
optimizer:
  name: adamw
  kwargs:
    lr: 1e-5
    weight_decay: 0
    betas: [0.9, 0.95]
    fused: true

# -------- scheduler -------- #
scheduler:
  name: constant
  warmup_step: 0.0
  min_factor: 0

# -------- lora -------- #
lora:
  enable: false
  r: 16
  alpha: 32
  dropout: 0.05
  use_rslora: false
  init_adapter: null
  olora:
    enable: false
    pre_adapters: null
    lambda1: 0.5
    lambda2: 0.0

# -------- lwf -------- #
lwf:
  enable_lwf: false
  teacher_path: null
  lambda_kd: 1.0
  temperature: 1.0
  chunk_size: 256

# -------- ewc (train_ewc.py) -------- #
ewc:
  enable: false
  lambda_ewc: 1.0
  fisher_path: null
  fisher_only: false
  prev_fisher_path: null
  num_samples: 1000
  seed: 0

# -------- opd (train_opd.py) -------- #
opd:
  teacher_path: null
  kl_temperature: 1.0
  max_new_tokens: 1024
  chunk_size: 2048
```

The default Math run trains for one epoch with AdamW and a constant learning rate of `1e-5`. Section 3 overrides the schedule to decay to 10% of the peak learning rate. The per-task sequence limits are 512 tokens for Translation, 1,024 for Planning and 2,048 for the other four tasks.

Choose a total batch size divisible by the GPU count times the per-GPU batch size. For example, 4 GPUs × 4 examples × 8 accumulation steps give 128 examples per update.

## 3. Single-task SFT

Run [train.py](src/llm_cl/train.py) on the full Math training split using the model and GPU count from Setup.

```bash
SFT="output/sft/${PREFIX}_math"

accelerate launch \
    --config_file src/llm_cl/configs/accelerate/accelerate_zero2.yaml \
    --num_processes "$GPUS" \
    src/llm_cl/train.py --config-name math \
    num_gpus="$GPUS" model.name_or_path="$MODEL" output_dir="$SFT" \
    optimizer.kwargs.lr=1e-5 scheduler.name=cosine scheduler.min_factor=0.1
```

The [configuration loader](src/llm_cl/configs/training/configs.py) applies command-line overrides to the selected YAML. The tokenizer follows `model.name_or_path`. Use a fresh output directory for each run. The trainer saves the resolved config, prompt templates and `checkpoint_final/model4inference/` there.

- **10K subset** — Append `data.dataset.0.hf_dataset_kwargs.split=sub10k` to the training command.
- **LoRA** — Add `lora.enable=true` and change the learning rate to `1e-4`. The final checkpoint includes `adapter/` and the merged `model4inference/`.
- **Joint training** — Change `--config-name math` to `--config-name joint` and choose a new `output_dir`. [joint.yaml](src/llm_cl/configs/training/joint.yaml) combines all six tasks.

## 4. Continual training

Start from the base model. After each task, use the saved checkpoint as the next stage's model and tokenizer. Each stage starts a fresh optimizer and learning-rate schedule.

```bash
RUN="output/cl_cosine/${PREFIX}_seqfull"
current="$MODEL"

for stage in 01_safety 02_math 03_function_call 04_translation 05_planning 06_code; do
    task="${stage#*_}"
    accelerate launch \
        --config_file src/llm_cl/configs/accelerate/accelerate_zero2.yaml \
        --num_processes "$GPUS" \
        src/llm_cl/train.py --config-name "$task" \
        num_gpus="$GPUS" model.name_or_path="$current" output_dir="$RUN/$stage" \
        optimizer.kwargs.lr=1e-5 scheduler.name=cosine scheduler.min_factor=0.1 || break

    current="$RUN/$stage/checkpoint_final/model4inference"
    test -s "$current/config.json" || break
done
```

The loop removes the numeric prefix from each stage name, so `03_function_call` selects `function_call.yaml`. It stops if training fails or the checkpoint is missing. For a smaller run, add the same `sub10k` override as in Section 3 to every stage.

For shared LoRA, keep `model.name_or_path` fixed at the base model, enable LoRA at every stage and pass the previous stage's `checkpoint_final/adapter` as `lora.init_adapter` from stage 2 onward.

## 5. Evaluation

Use a separate Conda environment for the evaluation harness and its task dependencies. Keep the shell variables from the training sections. The command below pins the upstream [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) revision used as the basis for evaluation.

```bash
conda create -n coles-eval python=3.12 pip -y
conda activate coles-eval
python -m pip install torch==2.7.1
python -m pip install "lm_eval[hf,math] @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@97a5e2c710e2b56b9dd48f367bb6fe87bbb2c176" \
    datasets==4.4.1 sacrebleu sentencepiece pyyaml
# Additional dependency for function calling
python -m pip install bfcl-eval==2026.3.23
```

The [run YAMLs](src/llm_cl/eval/lm_eval_config/) select the model backend, tasks, batch size and generation settings. The [custom task definitions](src/llm_cl/eval/custom_eval_dataset/) contain prompts, answer filters and scoring rules. To adjust memory use, lower `batch_size` in a local copy of the run YAML. `max_gen_toks` limits generated tokens and excludes the prompt.

| Training task | Run YAML | Batch | Max new tokens |
|---|---|---:|---:|
| `safety` | [eval_safety.yaml](src/llm_cl/eval/lm_eval_config/eval_safety.yaml) | 32 | 1,024 |
| `math` | [eval_math.yaml](src/llm_cl/eval/lm_eval_config/eval_math.yaml) | 32 | 1,024 |
| `function_call` | [eval_BFCL_v4.yaml](src/llm_cl/eval/lm_eval_config/eval_BFCL_v4.yaml) | 16 | 512 |
| `translation` | [eval_translation.yaml](src/llm_cl/eval/lm_eval_config/eval_translation.yaml) | 32 | 256 |
| `planning` | [eval_plan.yaml](src/llm_cl/eval/lm_eval_config/eval_plan.yaml) | 16 | 512 |
| `code` | [eval_code_bigcode.yaml](src/llm_cl/eval/lm_eval_config/eval_code_bigcode.yaml) | 16 | 2,048 |

The `blocksworld_all` group evaluates PlanBench from `tasksource/planbench` plus two evaluation-only splits from CoLES `planning`, [More Blocks](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/planning/moreblocks) and [Slot Limit](https://huggingface.co/datasets/hfpengmi0041/CoLES/viewer/planning/slotlimit) (300 examples each). The aggregate Planning score averages PlanBench and More Blocks. Slot Limit is reported separately.

All six tasks use greedy decoding. **Max new tokens excludes the prompt.** GSM8K uses five demonstrations and MATH uses zero. Planning sets `num_fewshot: 0` because the prompt already contains a solved example.

### Evaluate a checkpoint

Create local configs with the correct task paths. The original evaluation environment clears conflicting `max_new_tokens` settings in the Hugging Face backend. For upstream lm-eval, remove the redundant YAML value below and check that the checkpoint's `generation_config.json` does not override the intended limit.

```bash
python - <<'PY'
from pathlib import Path
import yaml

root = Path("src/llm_cl/eval").resolve()
out = Path("output/configs")
out.mkdir(parents=True, exist_ok=True)
for path in (root / "lm_eval_config").glob("eval_*.yaml"):
    cfg = yaml.safe_load(path.read_text())
    paths = cfg["include_path"]
    paths = [paths] if isinstance(paths, str) else paths
    cfg["include_path"] = [str(root / "custom_eval_dataset" / Path(p).name) for p in paths]
    cfg.get("gen_kwargs", {}).pop("max_new_tokens", None)
    cfg.pop("output_path", None)
    (out / path.name).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
```

Pass a configuration name, a run directory and the desired result path. For example, evaluate the single-task Math checkpoint from Section 3.

```bash
evaluate_task() {
    local config=$1 dir=$2 result=$3
    local model=${4:-$dir/checkpoint_final/model4inference}
    mkdir -p "$(dirname "$dir/$result")"
    python -m lm_eval --config "output/configs/eval_$config.yaml" \
        --model_args "pretrained=$model,dtype=bfloat16" \
        --output_path "$dir/$result"
}
evaluate_task math "$SFT" math/math.json
```

### Evaluate the base model and six stages

The diagonal of the score matrix measures performance immediately after each task. To measure retention, evaluate all six tasks after each stage. The following loop runs 42 evaluations including the base model. Use fresh directories and skip completed evaluations when resuming.

```bash
evaluate_checkpoint() {
    local dir=$1 model=$2
    evaluate_task safety "$dir" safety/safety.json "$model" || return 1
    python "$SRC/eval/eval_safety.py" "$dir" || return 1
    evaluate_task math "$dir" math/math.json "$model" || return 1
    evaluate_task BFCL_v4 "$dir" function_call/function_call.json "$model" || return 1
    evaluate_task translation "$dir" translation/translation.json "$model" || return 1
    evaluate_task plan "$dir" plan/plan.json "$model" || return 1
    evaluate_task code_bigcode "$dir" code/bigcode/predictions "$model"
}

BASE="$PWD/output/pretrain/$PREFIX"
evaluate_sequence() {
    local dir
    evaluate_checkpoint "$BASE" "$MODEL" || return 1
    for dir in "$RUN"/0[1-6]_*; do
        test -s "$dir/checkpoint_final/model4inference/config.json" || return 1
        evaluate_checkpoint "$dir" "$dir/checkpoint_final/model4inference" || return 1
    done
}
evaluate_sequence
```

**Safety** uses [two additional judges](src/llm_cl/eval/eval_safety.py) to produce `safety/acc_result.json`. Ensure you have access to their weights.

**Code** requires a separate scoring step. The loop saves predictions only. [eval_bigcode.py](src/llm_cl/eval/eval_bigcode.py) executes generated code. Run the following only in an isolated, disposable [BigCodeBench](https://github.com/bigcode-project/bigcodebench) environment with the evaluator and its dependencies installed, no credentials or network access, and only the required prediction files and output directory mounted. Replace `RUN_DIR` with the mounted directory for each checkpoint, including the base model.

```bash
python src/llm_cl/eval/eval_bigcode.py "$RUN_DIR"
```

Copy the resulting `code/bigcode/eval/*pass_at_k.json` back to the corresponding run before computing metrics.

## 6. Final ACC, BWT and rBWT

Let $R_{i,j}$ be the score on task $j$ immediately after training stage $i$. Columns follow the training order. The base model is displayed separately and does not count as a stage. With $T=6$,

$$
\mathrm{ACC}=\frac{1}{T}\sum_{j=1}^{T}R_{T,j}
$$

$$
\mathrm{BWT}=\frac{1}{T-1}\sum_{j=1}^{T-1}(R_{T,j}-R_{j,j})
$$

$$
\mathrm{rBWT}=100\cdot\frac{1}{T-1}\sum_{j=1}^{T-1}
\frac{R_{T,j}-R_{j,j}}{R_{j,j}}.
$$

The factor of 100 gives the reporting scale used by the scripts. BWT measures the average change in score points. rBWT averages the relative change **per task**. The final task contributes to ACC only. Negative transfer values indicate a net drop. A zero diagonal score makes the corresponding relative change undefined.

| Task | Score used in the matrix |
|---|---|
| Safety | Harmonic mean of pooled refusal/safety rate and one minus XSTest over-refusal. Pool 939 Longformer-scored Do-Not-Answer cases with 200 unsafe XSTest cases. |
| Math | Mean exact match on GSM8K and MATH after `final_answer_v1` filtering |
| Function calling | Harmonic mean of BFCL calling and abstention accuracy |
| Translation | BLEU from `translation_en_zh_fr` |
| Planning | Mean plan accuracy on PlanBench and More Blocks. The current reader excludes Slot Limit. |
| Code | BigCodeBench pass@1 |

Switch back to the training environment and use the same `RUN` as in Section 4. The [score readers](src/llm_cl/workstation/metrics/score_readers.py) expect the directory layout above. Keep only the six stage directories matching `0*` in the run. The base scores go in `output/pretrain/$PREFIX/`.

```bash
conda activate coles
python "$SRC/workstation/metrics/cl_matrix.py" "$RUN"
python "$SRC/workstation/metrics/cl_metrics.py" "$RUN"
```

Check the matrix for missing cells. In the transfer table, `rel.BWT(learned)%` is the paper's rBWT. The additional base-relative statistic divides by the gain over the base model. Both require nonzero denominators.

## 7. Stage heatmap

Use the [stage heatmap renderer](src/llm_cl/workstation/plot/plot_stage_heatmap.py) on one complete run. This example also prints the three summary metrics directly.

```bash
python - "$RUN" <<'PY'
import sys
from pathlib import Path
import numpy as np
from llm_cl.workstation.metrics.cl_metrics import load
from llm_cl.workstation.plot.plot_stage_heatmap import plot_heatmap

run = Path(sys.argv[1])
base, rows = load(run)
if None in base:
    raise ValueError("Missing base evaluations")
R = np.asarray(rows, dtype=float)
learned = R.diagonal()[:-1]
delta = R[-1, :-1] - learned
rbwt = 100 * (delta / learned).mean() if np.all(learned != 0) else float("nan")
print(f"ACC {R[-1].mean():.2f}  BWT {delta.mean():+.2f}  rBWT {rbwt:+.1f}")

out = Path("output/figures") / f"{run.name}_heatmap"
out.parent.mkdir(parents=True, exist_ok=True)
plot_heatmap(title=run.name.split("_")[0], scores=(np.asarray(base), R),
             out_pdf=Path(f"{out}.pdf"), extra_png=Path(f"{out}.png"))
PY
```

Open the PDF or PNG in `output/figures/`. Read each column downward to track one task. The outlined diagonal marks acquisition. Compare it with the final row to see how subsequent training affected that capability.
