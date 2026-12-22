#!/bin/bash --login

#SBATCH --job-name=cl_opd_stage
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu-highmem
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=36:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Single-stage On-Policy Distillation (OPD) continual learning job (Full or SeqLoRA).
# Designed to be chained across 01_safety .. 06_code via `sbatch --dependency=afterok:<prev_jid>`
# so each stage gets its own full 36h Slurm walltime budget and triggers its 6 evaluations immediately.
#
# No mid-stage checkpoints (train_opd.py cannot resume; a rerun restarts the stage), so save_steps stays at the
# config default (null).
#
# Usage:
#   sbatch sbatch_cl_opd_stage.sh <mode:full|lora> <base_model> <task> <stage_dir> <prev_stage_dir|none> <teacher_path> [extra overrides...]

set -euo pipefail

if [[ $# -lt 6 ]]; then
    echo "Usage: sbatch $0 <full|lora> <base_model> <task> <stage_dir> <prev_stage_dir|none> <teacher_path> [overrides...]" >&2
    exit 1
fi

MODE="$1"
BASE_MODEL="$2"
TASK="$3"
STAGE_DIR="$4"
PREV_STAGE_DIR="$5"
TEACHER_PATH="$6"
shift 6

ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-/scratch/pawsey1015/pmi/llm_cl/src/llm_cl/configs/accelerate/accelerate_zero2.yaml}"
export HF_DATASETS_CACHE="/scratch/pawsey1015/pmi/.cache/hf_datasets_jobs/${SLURM_JOB_ID}"
export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
trap 'rm -rf "${HF_DATASETS_CACHE}" "${TMPDIR}"' EXIT
mkdir -p "$HF_DATASETS_CACHE" "$TMPDIR"

export NUM_GPUS="${SLURM_GPUS_ON_NODE:-4}"
echo "=== $(date '+%F %T') OPD Stage [$MODE] base=$BASE_MODEL task=$TASK gpus=$NUM_GPUS ==="
echo "  stage_dir      : $STAGE_DIR"
echo "  prev_stage_dir : $PREV_STAGE_DIR"
echo "  teacher_path   : $TEACHER_PATH"

if [[ ! -f "${TEACHER_PATH}/config.json" ]]; then
    echo "Teacher checkpoint missing config.json: $TEACHER_PATH" >&2
    exit 1
fi

NEXT_CHECKPOINT="${STAGE_DIR}/checkpoint_final/model4inference"
NEXT_ADAPTER="${STAGE_DIR}/checkpoint_final/adapter"

if [[ "$MODE" == "full" && -f "${NEXT_CHECKPOINT}/config.json" ]]; then
    echo "Stage already completed: $NEXT_CHECKPOINT"
    exit 0
elif [[ "$MODE" == "lora" && -f "${NEXT_CHECKPOINT}/config.json" && -f "${NEXT_ADAPTER}/adapter_config.json" ]]; then
    echo "LoRA stage already completed: $NEXT_CHECKPOINT"
    exit 0
fi

if [[ -e "$STAGE_DIR" ]]; then
    INCOMPLETE="${STAGE_DIR}.incomplete_$(date +%Y%m%d-%H%M%S)"
    echo "Moving unfinished stage dir $STAGE_DIR -> $INCOMPLETE"
    mv "$STAGE_DIR" "$INCOMPLETE"
fi

STAGE_ARGS=(
    "scheduler.name=cosine"
    "scheduler.min_factor=0.1"
    "opd.teacher_path=$TEACHER_PATH"
)

if [[ "$MODE" == "full" ]]; then
    if [[ "$PREV_STAGE_DIR" == "none" ]]; then
        INPUT_MODEL="$BASE_MODEL"
    else
        INPUT_MODEL="${PREV_STAGE_DIR}/checkpoint_final/model4inference"
        if [[ ! -f "${INPUT_MODEL}/config.json" ]]; then
            echo "Previous stage model4inference missing: $INPUT_MODEL" >&2
            exit 1
        fi
    fi
elif [[ "$MODE" == "lora" ]]; then
    INPUT_MODEL="$BASE_MODEL"
    STAGE_ARGS+=(
        "lora.enable=true"
        "optimizer.kwargs.lr=1e-4"
    )
    if [[ "$PREV_STAGE_DIR" != "none" ]]; then
        PREV_ADAPTER="${PREV_STAGE_DIR}/checkpoint_final/adapter"
        if [[ ! -f "${PREV_ADAPTER}/adapter_config.json" ]]; then
            echo "Previous stage LoRA adapter missing: $PREV_ADAPTER" >&2
            exit 1
        fi
        STAGE_ARGS+=("lora.init_adapter=$PREV_ADAPTER")
    fi
else
    echo "Unsupported MODE: $MODE (expected full or lora)" >&2
    exit 1
fi

MODEL_OVERRIDES=()
if [[ "$BASE_MODEL" == "Qwen/Qwen3-4B-Base" ]]; then
    MODEL_OVERRIDES+=("data.batch_size=2" "opd.rollout_batch_size=8")
fi
if [[ "$BASE_MODEL" == "meta-llama/Llama-3.1-8B" ]]; then
    MODEL_OVERRIDES+=("data.batch_size=1" "opd.rollout_batch_size=4")
fi

module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

srun --nodes=1 --ntasks=1 \
    --cpus-per-task="$((8 * NUM_GPUS))" \
    --gres="gpu:${NUM_GPUS}" \
    singularity exec \
    --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
    /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -euo pipefail
        source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
        cd /scratch/pawsey1015/pmi/llm_cl/src/llm_cl
        exec accelerate launch \
            --config_file "$1" \
            --num_processes "$2" \
            --main_process_port "$3" \
            /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train_opd.py \
            --config-name "$4" \
            "num_gpus=$2" \
            "model.name_or_path=$5" \
            "output_dir=$6" \
            "${@:7}"
    ' bash \
    "$ACCELERATE_CONFIG" \
    "$NUM_GPUS" \
    "$((20000 + SLURM_JOB_ID % 20000))" \
    "$TASK" \
    "$INPUT_MODEL" \
    "$STAGE_DIR" \
    "${MODEL_OVERRIDES[@]}" \
    "${STAGE_ARGS[@]}" \
    "$@"

if [[ ! -f "${NEXT_CHECKPOINT}/config.json" ]]; then
    echo "Checkpoint missing or incomplete after training: $NEXT_CHECKPOINT" >&2
    exit 1
fi
if [[ "$MODE" == "lora" && ! -f "${NEXT_ADAPTER}/adapter_config.json" ]]; then
    echo "LoRA adapter missing or incomplete after training: $NEXT_ADAPTER" >&2
    exit 1
fi

echo "=== $(date '+%F %T') OPD Stage [$MODE] $TASK finished -> $NEXT_CHECKPOINT ==="
