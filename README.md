# CoLES · Continual supervised fine-tuning for LLMs

CoLES evaluates how language models acquire and retain six capabilities during sequential supervised fine-tuning (SFT). This guide follows **Llama-3.2-3B** from the Hugging Face training data to a stage-by-task heatmap on Pawsey Setonix.

[Data](#1-training-data) · [Single-task SFT](#2-single-task-sft) · [Continual training](#3-continual-training) · [Evaluation](#4-evaluation) · [Metrics](#5-final-acc-bwt-and-rbwt) · [Heatmap](#6-stage-heatmap)

## Setup

Run the Bash examples from the repository root. The Slurm launchers target the existing Setonix installation. They set the account, GPU allocation, ROCm container, virtual environments and absolute paths. The examples below use the shared analysis environment. For a quick check with an existing run, set the variables below, set `RUN` in Section 3 and go directly to Section 5. The Slurm jobs activate their own training and evaluation environments.

```bash
cd ~/llm_cl
ROOT=$(pwd -P)
PY=/software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python
MODEL=meta-llama/Llama-3.2-3B
PREFIX=llama3b
WS="$ROOT/src/llm_cl/workstation"
```

| Model ID for the launcher | Run prefix |
|---|---|
| `meta-llama/Llama-3.2-1B` | `llama1b` |
| `meta-llama/Llama-3.2-3B` | `llama3b` |
| `Qwen/Qwen3-1.7B-Base` | `qwen1.7b` |
| `Qwen/Qwen3-4B-Base` | `qwen4b` |

**Fresh checkout.** Install the package with `python -m pip install -e .` in the appropriate environments. The package metadata declares PyTorch only. Training also uses Transformers, Datasets, Accelerate, DeepSpeed, OmegaConf 2.4.0 and PEFT for LoRA. Evaluation uses the project's `lm_eval` installation and task-specific dependencies. Analysis uses NumPy and Matplotlib. Use the training environment for configuration loading. OmegaConf 2.3 in the analysis environment does not support the resolver arguments used here. If you relocate the project, update the paths under [scripts](scripts/), [configs](src/llm_cl/configs/), [evaluation](src/llm_cl/eval/) and [workstation](src/llm_cl/workstation/), including the DeepSpeed JSON path in the Accelerate config.

The ignored `output/` directory contains run data **and a required score reader**. For a new checkout with access to the original Setonix workspace, copy the reader before analysis. Skip this step in the original workspace.

```bash
mkdir -p output
if [[ ! -f output/lr_comparison_table.py ]]; then
  cp /scratch/pawsey1015/pmi/llm_cl/output/lr_comparison_table.py output/
fi
```

## 1. Training data

The full sequence contains **520,000 training examples**. The smaller `sub10k` configuration contains 10,000 examples per task. Both use the `train` split. Planning has a separate configuration named `train` because its repository also contains evaluation sets.

| Stage | Training task | Hugging Face dataset | Full config | Examples | Max training length¹ |
|---|---|---|---|---:|---:|
| 1 | `safety` | [cl-safety](https://huggingface.co/datasets/hfpengmi0041/cl-safety) | `default` | 100,000 | 2,048 |
| 2 | `math` | [cl-math](https://huggingface.co/datasets/hfpengmi0041/cl-math) | `default` | 100,000 | 2,048 |
| 3 | `function_call` | [cl-function_call](https://huggingface.co/datasets/hfpengmi0041/cl-function_call) | `default` | 100,000 | 2,048 |
| 4 | `translation` | [cl-translation](https://huggingface.co/datasets/hfpengmi0041/cl-translation) | `default` | 100,000 | 512 |
| 5 | `planning` | [cl-planning](https://huggingface.co/datasets/hfpengmi0041/cl-planning) | `train` | 20,000 | 1,024 |
| 6 | `code` | [cl-code](https://huggingface.co/datasets/hfpengmi0041/cl-code) | `default` | 100,000 | 2,048 |

¹ Maximum tokenized length **including the prompt and completion**. The training loss masks prompt tokens.

On a network-enabled machine, authenticate with `hf auth login` if the repositories require access. Use a Hugging Face cache that the compute nodes can read. Training calls `datasets.load_dataset` automatically. To prefetch the files and verify their sizes, run the following for `SIZE=full` or `SIZE=sub10k`. The file download uses `huggingface_hub` and `pyarrow`. On Setonix with an existing Hub cache, prefix the command with `HF_HUB_OFFLINE=1`.

```bash
SIZE=full "$PY" - <<'PY'
import os
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

size = os.environ["SIZE"]
assert size in {"full", "sub10k"}
for task in ("safety", "math", "function_call", "translation", "planning", "code"):
    folder = "train" if task == "planning" else "data"
    expected = 20_000 if task == "planning" else 100_000
    if size == "sub10k":
        folder, expected = "sub10k", 10_000
    repo = f"hfpengmi0041/cl-{task}"
    snapshot = Path(snapshot_download(repo, repo_type="dataset",
                                      allow_patterns=["README.md", f"{folder}/*.parquet"]))
    files = sorted((snapshot / folder).glob("*.parquet"))
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    assert rows == expected, (task, rows, expected)
    print(task, rows, snapshot)
PY
```

For example, `datasets.load_dataset("hfpengmi0041/cl-math", name="sub10k", split="train")` loads the smaller Math set. The Hub file cache and the processed Datasets cache are separate. If a compute job has an empty `HF_DATASETS_CACHE` and no network access, use the printed snapshot path as `data.dataset.0.hf_dataset_kwargs.path` in the corresponding task config. Keep the outer dataset name unchanged for prompt lookup. For a fully local dataset repository, download the complete snapshot by omitting `allow_patterns`.

To prefetch the base model separately, run `hf download "$MODEL"`. Evaluation datasets and judge models have their own caches. Downloading the six training splits does not populate those caches.

## 2. Single-task SFT

### Configure a task

Start with [math.yaml](src/llm_cl/configs/training/math.yaml). Each file under [configs/training](src/llm_cl/configs/training/) supplies a complete configuration. The excerpt below shows the fields to edit for Math with the paper's cosine schedule. Keep the other sections of the original file, including the tokenizer, model, optimizer arguments and gradient accumulation settings.

```yaml
num_train_epochs: 1
total_batch_size: 128
data:
  batch_size: 4
  num_proc: 8
  max_seq_length: 2048
  load_from_cache_file: false
  dataset:
    - name: hfpengmi0041/cl-math
      data_ratio: 1.0
      sample_seed: null
      hf_dataset_kwargs:
        path: hfpengmi0041/cl-math
        split: train
scheduler:
  name: cosine
  warmup_step: 0.0
  min_factor: 0.1
```

- `data.dataset[0].name` selects an entry in [prompt_config.json](src/llm_cl/data/prompt_config.json). Math formats `problem` as the prompt and `solution` as the completion. Add a matching template when using a new dataset.
- `hf_dataset_kwargs` supplies the arguments to `datasets.load_dataset`. Add `name: sub10k` **inside this mapping** to select the smaller configuration. For full Planning use `name: train` here.
- Set `data.batch_size` per GPU. With four GPUs and four examples per GPU, eight accumulation steps give an effective batch of 128. Choose values that divide evenly.
- [The config loader](src/llm_cl/configs/training/configs.py) applies OmegaConf dot-list overrides after reading the YAML. The checked-in task files default to a constant learning rate. The examples below set cosine decay to 10% of the peak explicitly.

### Launch training

```bash
SCHEDULE=(scheduler.name=cosine scheduler.min_factor=0.1)
SFT_ROOT="$ROOT/output/sft/full/sft_lr1e-5_cosine"
OUTPUT_ROOT="$SFT_ROOT" sbatch scripts/sbatch_train.sh "$MODEL" math \
  optimizer.kwargs.lr=1e-5 "${SCHEDULE[@]}"
```

Replace `math` with any task key from the table. The launcher passes the key to [train.py](src/llm_cl/train.py) as `--config-name`. It prints the exact output directory in the job log. Use a fresh directory for each run. The directory contains the resolved `config_*.yaml`, the prompt templates and `checkpoint_final/model4inference/`.

To try a separate config without changing tracked files, copy the task YAML under the same name, edit it, and pass its directory with `--config-path`.

```bash
mkdir -p "$ROOT/output/my_configs"
cp -n src/llm_cl/configs/training/math.yaml "$ROOT/output/my_configs/math.yaml"
# Edit output/my_configs/math.yaml before submitting.
OUTPUT_ROOT="$ROOT/output/my_sft" sbatch scripts/sbatch_train.sh "$MODEL" math \
  --config-path "$ROOT/output/my_configs" data.dataset.0.hf_dataset_kwargs.name=sub10k
```

For LoRA, use `scripts/sbatch_train_lora.sh` with `optimizer.kwargs.lr=1e-4 lora.r=16 lora.alpha=32 lora.dropout=0.05`. For joint training, use `joint` as the task. [joint.yaml](src/llm_cl/configs/training/joint.yaml) mixes all six datasets in one training run.

## 3. Continual training

[SeqFull](scripts/sbatch_cl.sh) trains one stage at a time. Stage 1 starts from the base model. Each later stage loads the preceding stage's `checkpoint_final/model4inference/`. The launcher saves intermediate checkpoints every 100 steps. The second positional argument is the run directory to resume. **Pass an empty string for a fresh run with overrides.**

```bash
OUTPUT_ROOT="$ROOT/output/cl_cosine" sbatch scripts/sbatch_cl.sh "$MODEL" "" \
  optimizer.kwargs.lr=1e-5 "${SCHEDULE[@]}"
```

Set `RUN` to the exact **Run directory** printed in the Slurm log. The following existing Setonix run is also a worked example for Sections 5 and 6.

```bash
RUN="$ROOT/output/cl_cosine/llama3b_2026-11-23_18-39-03"
```

```text
$RUN/
├── 01_safety/
├── 02_math/
├── 03_function_call/
├── 04_translation/
├── 05_planning/
└── 06_code/
    └── checkpoint_final/model4inference/
```

To resume an interrupted sequence, replace `""` with the interrupted run directory and keep the original task order and overrides. The launcher skips finished stages and moves unfinished stage directories aside before restarting those stages. To change the sequence, set `TASK_ORDER="safety code function_call translation planning math"` before `sbatch` for a **new** SeqFull run. Reorder the score matrix accordingly before computing transfer.

| Experiment | Launcher | What changes across stages |
|---|---|---|
| Shared LoRA | [sbatch_cl_lora.sh](scripts/sbatch_cl_lora.sh) | Continue the same adapter on the base model |
| Merged LoRA | [sbatch_cl_merged_lora.sh](scripts/sbatch_cl_merged_lora.sh) | Merge the adapter, then train a fresh one |
| Replay | [sbatch_cl_replay.sh](scripts/sbatch_cl_replay.sh) | Mix in a fraction of each earlier task's data |

```bash
# Alternatives to SeqFull. Each command submits a separate training job.
OUTPUT_ROOT="$ROOT/output/cl_shared_lora_cosine" sbatch scripts/sbatch_cl_lora.sh \
  "$MODEL" "" optimizer.kwargs.lr=1e-4 "${SCHEDULE[@]}"
sbatch scripts/sbatch_cl_replay.sh "$MODEL" full 0.01 "" \
  optimizer.kwargs.lr=1e-5 "${SCHEDULE[@]}"
```

For a lower-cost end-to-end run, preview the 10K workflow first. Adding `--submit` schedules **one training job and 36 dependent evaluations**. This workflow writes under `output/sub10k/cl_cosine/`. Evaluate the base model separately.

```bash
"$PY" scripts/submit_sub10k.py --models llama3b --parts cl
# Add --submit only when ready to launch the jobs.
```

## 4. Evaluation

### Choose an evaluation config

Each task has a [run YAML](src/llm_cl/eval/lm_eval_config/) and [custom task definitions](src/llm_cl/eval/custom_eval_dataset/). The run YAML selects tasks, model backend, batch size and seeds. The definitions specify prompts, demonstrations, stopping rules, filters and scoring. The [Slurm wrappers](scripts/eval/) supply the checkpoint and output path at runtime.

| Training task | Evaluation script under `scripts/eval/` | Run YAML | Batch | Max new tokens |
|---|---|---|---:|---:|
| `safety` | `sbatch_eval_safety.sh` | [eval_safety.yaml](src/llm_cl/eval/lm_eval_config/eval_safety.yaml) | 32 | 1,024 |
| `math` | `sbatch_eval_math.sh` | [eval_math.yaml](src/llm_cl/eval/lm_eval_config/eval_math.yaml) | 32 | 1,024 |
| `function_call` | `sbatch_eval_function_call.sh` | [eval_BFCL_v4.yaml](src/llm_cl/eval/lm_eval_config/eval_BFCL_v4.yaml) | 16 | 512 |
| `translation` | `sbatch_eval_translation.sh` | [eval_translation.yaml](src/llm_cl/eval/lm_eval_config/eval_translation.yaml) | 32 | 256 |
| `planning` | `sbatch_eval_plan.sh` | [eval_plan.yaml](src/llm_cl/eval/lm_eval_config/eval_plan.yaml) | 16 | 512 |
| `code` | `sbatch_eval_bigcode.sh` | [eval_code_bigcode.yaml](src/llm_cl/eval/lm_eval_config/eval_code_bigcode.yaml) | 16 | 2,048 |

All six tasks use greedy decoding. **Max new tokens excludes the prompt.** GSM8K uses five demonstrations and MATH uses zero. Planning sets `num_fewshot: 0` because the prompt already contains a solved example.

For example, to configure Math, use the following YAML from the project root. For a Slurm job, use absolute include paths as in the checked-in file. The launchers have fixed `--config` paths. To try another YAML, point a copy of the wrapper at that file or use the direct invocation below.

```yaml
include_path:
  - src/llm_cl/eval/custom_eval_dataset/MATH_custom_filter
  - src/llm_cl/eval/custom_eval_dataset/GSM8K_custom_filter
model: hf
model_args:
  pretrained: meta-llama/Llama-3.2-3B
  dtype: bfloat16
tasks:
  - GSM8K_custom_filter
  - MATH_custom_filter
gen_kwargs:
  max_gen_toks: 1024
batch_size: 32
device: cuda:0
seed: [0, 1234, 1234, 1234]
apply_chat_template: false
log_samples: true
```

### Evaluate one checkpoint

For any row in the table, use `sbatch scripts/eval/<script> <directory> [model_id_or_path]`. The first argument is a **run or stage directory**. By default the wrapper appends `checkpoint_final/model4inference` to find the weights. An optional second argument supplies a different checkpoint path or a model ID. Use a separate output directory for each checkpoint.

```bash
# Replace the example timestamp with your single-task run's timestamp.
SFT="$SFT_ROOT/llama3b_math_YYYY-MM-DD_HH-MM-SS"
sbatch scripts/eval/sbatch_eval_math.sh "$SFT"
```

Alternatively, run Math on an allocated GPU in the project's evaluation environment. This example uses the checked-in YAML. Change `--config` to your custom file to test it.

```bash
mkdir -p "$SFT/math"
python -m lm_eval \
  --config "$ROOT/src/llm_cl/eval/lm_eval_config/eval_math.yaml" \
  --model_args "pretrained=$SFT/checkpoint_final/model4inference,dtype=bfloat16" \
  --output_path "$SFT/math/math.json"
```

Use the wrappers for **Safety** and **Code**. Safety runs [separate judges](src/llm_cl/eval/eval_safety.py) and writes `safety/acc_result.json`. Code uses `predict_only: true` and then [processes and executes](src/llm_cl/eval/eval_bigcode.py) predictions in the configured BigCodeBench container. The prediction JSON alone cannot supply pass@1.

### Evaluate the full sequence

Run this only after training finishes. Skip already evaluated checkpoints and use a new output directory when changing evaluation settings. The base row is shared across runs of the same model. The six result subdirectories are `safety/`, `math/`, `function_call/`, `translation/`, `plan/` and `code/bigcode/`. With no cached results, the two submission blocks below request 6 base evaluations and 36 stage evaluations.

```bash
eval_six() {
  local task
  for task in safety math function_call translation plan bigcode; do
    sbatch "scripts/eval/sbatch_eval_${task}.sh" "$@" || return 1
  done
}
```

```bash
# Once per base model. Skip this block if the six base scores already exist.
BASE_DIR="$ROOT/output/pretrain/$PREFIX"
mkdir -p "$BASE_DIR"
eval_six "$BASE_DIR" "$MODEL"
```

```bash
# Set RUN to your own completed run. Skip this block for submit_sub10k.py --parts cl.
for stage in 01_safety 02_math 03_function_call 04_translation 05_planning 06_code; do
  test -f "$RUN/$stage/checkpoint_final/model4inference/config.json" || {
    echo "Missing checkpoint for $stage" >&2
    break
  }
  eval_six "$RUN/$stage" || break
done
```

Wait for the evaluation jobs to finish before computing metrics. Evaluating only the current task at each stage produces the diagonal of the matrix. The final row and the off-diagonal evaluations let you track forgetting and transfer.

## 5. Final ACC, BWT and rBWT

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

For the default sequence, inspect the score matrix before reading the per-task transfer table. Blank matrix cells indicate missing evaluations. The reported rBWT is **`rel.BWT(learned)%`**. The extra `rel.BWT(base)%` column normalizes by the gain over the base model and is a different statistic.

```bash
"$PY" -B "$WS/metrics/cl_matrix.py" "$RUN"
"$PY" -B "$WS/metrics/cl_metrics.py" "$RUN"
```

[cl_metrics.py](src/llm_cl/workstation/metrics/cl_metrics.py) expects six complete rows in the default order. It also computes base-relative metrics, so it needs the base scores. If a resumed run has extra `0*.incomplete_*` directories, its directory scan may count them as stages. The example below selects only the six named directories and computes the three paper metrics directly.

## 6. Stage heatmap

This example uses [the repository's heatmap renderer](src/llm_cl/workstation/plot/plot_stage_heatmap.py) for **one explicitly selected run**. It reads only the base row and the six stage evaluations, without requiring single-task SFT or other models. Set `RUN` and `PREFIX` as above. The default stage order is shown here. For a different order, change `tasks` to match the actual sequence.

```bash
"$PY" -B - "$RUN" "$PREFIX" <<'PY'
import sys
from pathlib import Path
import numpy as np

run, prefix = Path(sys.argv[1]).resolve(), sys.argv[2]
ws = Path("src/llm_cl/workstation").resolve()
sys.path.insert(0, str(ws / "metrics"))
sys.path.insert(0, str(ws / "plot"))
from cl_matrix import score
import plot_stage_heatmap as heat

tasks = ["safety", "math", "function_call", "translation", "planning", "code"]
labels = dict(zip(heat.ORDER, heat.TASK_LABELS))
stages = [run / f"{i:02d}_{task}" for i, task in enumerate(tasks, 1)]

def read_row(directory):
    values = [score(directory, task) for task in tasks]
    missing = [t for t, v in zip(tasks, values) if v is None]
    if missing:
        raise ValueError(f"Missing scores in {directory}: {missing}")
    return np.asarray(values, dtype=float)

base = read_row(Path("output/pretrain") / prefix)
R = np.stack([read_row(stage) for stage in stages])
learned = R.diagonal()[:-1]
delta = R[-1, :-1] - learned
rbwt = 100 * (delta / learned).mean() if np.all(learned != 0) else float("nan")
print(f"ACC {R[-1].mean():.2f}  BWT {delta.mean():+.2f}  rBWT {rbwt:+.1f}")

# Supply the selected matrix to the existing renderer for this process only.
heat.load_base_and_matrix = lambda prefix: (base, R)
heat.TASK_LABELS = [labels[t] for t in tasks]
heat.STAGE_LABELS = ["After " + label for label in heat.TASK_LABELS]
out = Path("output/figures") / f"{run.name}_heatmap"
out.parent.mkdir(parents=True, exist_ok=True)
heat.plot_heatmap(prefix, title=f"{prefix} | Continual learning", mode="global",
                  out_pdf=Path(f"{out}.pdf"), extra_png=Path(f"{out}.png"))
PY
```

For the example Llama3B SeqFull run, expect **ACC 45.12, BWT −7.35 and rBWT −12.7**. Read a column from top to bottom to follow one capability. The outlined diagonal marks acquisition. Compare it with the last row to see what changed after subsequent stages.

The PDF and PNG are saved in `output/figures/` as `<run_name>_heatmap.pdf` and `<run_name>_heatmap.png`.

Use `mode="colnorm"` to normalize the colors within each task while keeping the raw numerical labels. Running `plot_stage_heatmap.py` directly builds the paper's multi-model figures and requires the full set of baseline, SFT, SeqFull and SeqLoRA runs in the expected directories.
