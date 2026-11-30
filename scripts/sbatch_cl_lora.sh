#!/bin/bash --login

#SBATCH --job-name=continual_learning_lora
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Continual learning with SeqLoRA: one LoRA adapter trained through all stages.
#   - every stage starts from the original BASE_MODEL (W0 never changes);
#   - stage 1 creates the adapter, stage k >= 2 loads stage k-1's checkpoint_final/adapter
#     (lora.init_adapter) and keeps training it;
#   - each stage's checkpoint_final/model4inference is W0 + that stage's adapter, merged, for evaluation.
# r / alpha / dropout come from the task yamls (lora section) unless overridden; the adapter loaded
# at stage k >= 2 keeps the r / alpha / dropout it was created with.
# Output: output/cl_shared_lora_constant/<model>_lora_<date>/01_safety ... 06_code
# Usage: sbatch $0 BASE_MODEL [RESUME_RUN_DIR] [training overrides...]   (pass "" to give overrides
#        without resuming)

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch $0 BASE_MODEL [RESUME_RUN_DIR] [training overrides...]" >&2
    exit 1
fi
BASE_MODEL="$1"
RESUME_RUN_DIR="${2:-}"
shift
if [[ $# -gt 0 ]]; then
    shift
fi
case "$BASE_MODEL" in
    Qwen/Qwen3-1.7B-Base)
        MODEL_PREFIX="qwen1.7b"
        ;;
    Qwen/Qwen3-4B-Base)
        MODEL_PREFIX="qwen4b"
        ;;
    meta-llama/Llama-3.2-1B)
        MODEL_PREFIX="llama1b"
        ;;
    meta-llama/Llama-3.2-3B)
        MODEL_PREFIX="llama3b"
        ;;
    meta-llama/Llama-3.1-8B)
        MODEL_PREFIX="llama8b"
        ;;
    *)
        echo "Unsupported model: $BASE_MODEL" >&2
        exit 1
        ;;
esac
# Root folder for new runs; pass sbatch --export=OUTPUT_ROOT=<dir> to change it.
OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/pawsey1015/pmi/llm_cl/output/cl_shared_lora_constant}"
export HF_DATASETS_CACHE="/scratch/pawsey1015/pmi/.cache/hf_datasets_jobs/${SLURM_JOB_ID}"
mkdir -p "$HF_DATASETS_CACHE"

export NUM_GPUS="${SLURM_GPUS_ON_NODE:-1}"
echo "Detected GPUs from SLURM: $NUM_GPUS"

module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"

srun --nodes=1 --ntasks=1 \
    --cpus-per-task="$((8 * NUM_GPUS))" \
    --gres="gpu:${NUM_GPUS}" \
    singularity exec \
    --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
    /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -euo pipefail

        BASE_MODEL="$1"
        MODEL_PREFIX="$2"
        RESUME_RUN_DIR="$3"
        OUTPUT_ROOT="$4"
        shift 4
        MODEL_OVERRIDES=()
        if [[ "$BASE_MODEL" == "Qwen/Qwen3-4B-Base" ]]; then
            MODEL_OVERRIDES+=(data.batch_size=2)
        fi
        if [[ "$BASE_MODEL" == "meta-llama/Llama-3.1-8B" ]]; then
            MODEL_OVERRIDES+=(data.batch_size=1)
        fi
        source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
        cd /scratch/pawsey1015/pmi/llm_cl/src/llm_cl

        if [[ -n "$RESUME_RUN_DIR" ]]; then
            RUN_DIR="$RESUME_RUN_DIR"
            if [[ ! -d "$RUN_DIR" ]]; then
                echo "Resume directory does not exist: $RUN_DIR" >&2
                exit 1
            fi
        else
            RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
            RUN_DIR="${OUTPUT_ROOT}/${MODEL_PREFIX}_lora_${RUN_ID}"
            mkdir -p "$RUN_DIR"
        fi
        echo "Run directory: $RUN_DIR"

        TASKS=(safety math function_call translation planning code)

        PREV_ADAPTER=""
        for i in "${!TASKS[@]}"; do
            TASK="${TASKS[$i]}"

            printf -v STAGE_NAME "%02d_%s" "$((i + 1))" "$TASK"
            STAGE_DIR="${RUN_DIR}/${STAGE_NAME}"
            NEXT_CHECKPOINT="${STAGE_DIR}/checkpoint_final/model4inference"
            NEXT_ADAPTER="${STAGE_DIR}/checkpoint_final/adapter"

            if [[ -f "${NEXT_CHECKPOINT}/config.json" && -f "${NEXT_ADAPTER}/adapter_config.json" ]]; then
                echo "Found existing checkpoint and adapter for task: $TASK"
            else
                # SeqLoRA: always the base model; from stage 2 on, keep training the previous adapter
                STAGE_ARGS=("lora.enable=true")
                if [[ -n "$PREV_ADAPTER" ]]; then
                    STAGE_ARGS+=("lora.init_adapter=$PREV_ADAPTER")
                fi
                # An unfinished stage (e.g. from a job that failed or timed out) blocks a rerun, since
                # train.py refuses an existing output_dir: move it aside instead of deleting it.
                if [[ -e "$STAGE_DIR" ]]; then
                    INCOMPLETE="${STAGE_DIR}.incomplete_$(date +%Y%m%d-%H%M%S)"
                    echo "Moving unfinished stage $STAGE_DIR -> $INCOMPLETE"
                    mv "$STAGE_DIR" "$INCOMPLETE"
                fi
                echo "Starting task: $TASK"
                echo "Base model: $BASE_MODEL"
                echo "Input adapter: ${PREV_ADAPTER:-<new>}"
                echo "Output directory: $STAGE_DIR"

                accelerate launch \
                    --config_file /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/configs/accelerate/accelerate_zero2.yaml \
                    --num_processes "$NUM_GPUS" \
                    --main_process_port "$((20000 + SLURM_JOB_ID % 20000))" \
                    /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train.py \
                    --config-name "$TASK" \
                    "${MODEL_OVERRIDES[@]}" \
                    "num_gpus=$NUM_GPUS" \
                    "model.name_or_path=$BASE_MODEL" \
                    "output_dir=$STAGE_DIR" \
                    "save_steps=100" \
                    "$@" \
                    "${STAGE_ARGS[@]}"
            fi

            if [[ ! -f "${NEXT_CHECKPOINT}/config.json" ]]; then
                echo "Checkpoint missing or incomplete: $NEXT_CHECKPOINT" >&2
                exit 1
            fi
            if [[ ! -f "${NEXT_ADAPTER}/adapter_config.json" ]]; then
                echo "Adapter missing or incomplete: $NEXT_ADAPTER" >&2
                exit 1
            fi

            PREV_ADAPTER="$NEXT_ADAPTER"
            echo "Adapter ready for $TASK: $PREV_ADAPTER (merged model: $NEXT_CHECKPOINT)"
        done

        echo "Continual learning (SeqLoRA) completed."
        echo "Final adapter: $PREV_ADAPTER"
    ' bash "$BASE_MODEL" "$MODEL_PREFIX" "$RESUME_RUN_DIR" "$OUTPUT_ROOT" "$@"
