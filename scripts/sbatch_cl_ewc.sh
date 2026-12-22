#!/bin/bash --login

#SBATCH --job-name=continual_learning_ewc
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu-highmem
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=36:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Continual learning with online EWC (train_ewc.py). Every stage runs two launches:
#   1. train:  ewc.enable=true, ewc.fisher_path=<stage k-1>/ewc/fisher.safetensors (null at stage 1),
#              anchored to the weights the stage starts from;
#   2. Fisher: ewc.fisher_only=true on the stage's result, adding its normalised Fisher to the cumulative
#              one of stage k-1 -> <stage k>/ewc/fisher.safetensors (skipped after the last stage).
# Full fine-tuning (default): stage k starts from stage k-1's checkpoint_final/model4inference.
# USE_LORA=1: SeqLoRA, one adapter trained across stages on the base model (lora.init_adapter=<stage k-1
#             adapter>); the penalty and the Fisher cover the adapter's parameters only.
# Training defaults (before user overrides): scheduler.name=cosine scheduler.min_factor=0.1 save_steps=null,
#   lr 1e-5 (full) / 1e-4 with r=16, alpha=32 (LoRA).
# Resume: pass RESUME_RUN_DIR; finished trainings and Fishers are skipped, unfinished stages are moved aside.
#   Stage 1 has no Fisher (plain SFT), so it can be reused from a SeqFull / SeqLoRA baseline by symlinking
#   <run>/01_safety/checkpoint_final/{model4inference,adapter} before submitting with RESUME_RUN_DIR=<run>.
# Usage: sbatch [--export=ALL,OUTPUT_ROOT=<dir>,RUN_TAG=<tag>,USE_LORA=1] $0 BASE_MODEL [RESUME_RUN_DIR] [overrides...]
#   e.g. sbatch $0 meta-llama/Llama-3.2-3B "" ewc.lambda_ewc=0.1 ewc.num_samples=1000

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

USE_LORA="${USE_LORA:-0}"
if [[ "$USE_LORA" == "1" ]]; then
    OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/pawsey1015/pmi/llm_cl/output/cl_lora_ewc_cosine}"
    METHOD_TAG="lora_ewc"
else
    OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/pawsey1015/pmi/llm_cl/output/cl_ewc_cosine}"
    METHOD_TAG="ewc"
fi
RUN_TAG="${RUN_TAG:-}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-/scratch/pawsey1015/pmi/llm_cl/src/llm_cl/configs/accelerate/accelerate_zero2.yaml}"

# Per-job dataset cache: training and the Fisher launch of a stage share it, other jobs do not.
export HF_DATASETS_CACHE="/scratch/pawsey1015/pmi/.cache/hf_datasets_jobs/${SLURM_JOB_ID}"
mkdir -p "$HF_DATASETS_CACHE"

export NUM_GPUS="${SLURM_GPUS_ON_NODE:-4}"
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
        RUN_TAG="$5"
        ACCELERATE_CONFIG="$6"
        USE_LORA="$7"
        METHOD_TAG="$8"
        shift 8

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
            if [[ -n "$RUN_TAG" ]]; then
                RUN_DIR="${OUTPUT_ROOT}/${MODEL_PREFIX}_${METHOD_TAG}_${RUN_TAG}_${RUN_ID}"
            else
                RUN_DIR="${OUTPUT_ROOT}/${MODEL_PREFIX}_${METHOD_TAG}_${RUN_ID}"
            fi
            mkdir -p "$RUN_DIR"
        fi
        echo "Run directory: $RUN_DIR"

        launch() {
            accelerate launch \
                --config_file "$ACCELERATE_CONFIG" \
                --num_processes "$NUM_GPUS" \
                --main_process_port "$((20000 + SLURM_JOB_ID % 20000))" \
                /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train_ewc.py \
                --config-name "$TASK" \
                "${MODEL_OVERRIDES[@]}" \
                "num_gpus=$NUM_GPUS" \
                "$@"
        }

        # Same schedule as the SeqFull / SeqLoRA / O-LoRA / LwF baselines; overrides passed to sbatch come later and win.
        TRAIN_DEFAULTS=("scheduler.name=cosine" "scheduler.min_factor=0.1" "save_steps=null")
        if [[ "$USE_LORA" == "1" ]]; then
            TRAIN_DEFAULTS+=("optimizer.kwargs.lr=1e-4" "lora.r=16" "lora.alpha=32")
        else
            TRAIN_DEFAULTS+=("optimizer.kwargs.lr=1e-5")
        fi

        TASKS=(safety math function_call translation planning code)
        LAST=$(( ${#TASKS[@]} - 1 ))
        CURRENT_MODEL="$BASE_MODEL"    # full fine-tuning: the checkpoint this stage starts from
        PREV_ADAPTER="null"            # LoRA: the adapter this stage continues
        PREV_FISHER="null"             # cumulative Fisher of the earlier stages
        for i in "${!TASKS[@]}"; do
            TASK="${TASKS[$i]}"
            printf -v STAGE_NAME "%02d_%s" "$((i + 1))" "$TASK"
            STAGE_DIR="${RUN_DIR}/${STAGE_NAME}"
            NEXT_CHECKPOINT="${STAGE_DIR}/checkpoint_final/model4inference"
            NEXT_ADAPTER="${STAGE_DIR}/checkpoint_final/adapter"
            FISHER="${STAGE_DIR}/ewc/fisher.safetensors"

            if [[ "$USE_LORA" == "1" ]]; then
                MODEL_ARGS=("model.name_or_path=$BASE_MODEL" "lora.enable=true")
                DONE_FILE="${NEXT_ADAPTER}/adapter_config.json"
            else
                MODEL_ARGS=("model.name_or_path=$CURRENT_MODEL")
                DONE_FILE="${NEXT_CHECKPOINT}/config.json"
            fi

            # ---- 1. train ----
            if [[ -f "${NEXT_CHECKPOINT}/config.json" && -f "$DONE_FILE" ]]; then
                echo "Found existing checkpoint for task: $TASK"
            else
                if [[ -e "$STAGE_DIR" ]]; then
                    INCOMPLETE="${STAGE_DIR}.incomplete_$(date +%Y%m%d-%H%M%S)"
                    echo "Moving unfinished stage $STAGE_DIR -> $INCOMPLETE"
                    mv "$STAGE_DIR" "$INCOMPLETE"
                fi
                echo "Starting task: $TASK (model ${CURRENT_MODEL}, adapter ${PREV_ADAPTER}, EWC Fisher ${PREV_FISHER})"
                echo "Output directory: $STAGE_DIR"
                TRAIN_ARGS=("${MODEL_ARGS[@]}")
                if [[ "$USE_LORA" == "1" ]]; then
                    TRAIN_ARGS+=("lora.init_adapter=$PREV_ADAPTER")
                fi
                launch \
                    "output_dir=$STAGE_DIR" \
                    "${TRAIN_DEFAULTS[@]}" \
                    "$@" \
                    "${TRAIN_ARGS[@]}" \
                    "ewc.enable=true" \
                    "ewc.fisher_only=false" \
                    "ewc.fisher_path=$PREV_FISHER"
            fi
            if [[ ! -f "${NEXT_CHECKPOINT}/config.json" || ! -f "$DONE_FILE" ]]; then
                echo "Checkpoint missing or incomplete: $STAGE_DIR/checkpoint_final" >&2
                exit 1
            fi

            # ---- 2. Fisher of this stage (not needed after the last one) ----
            if [[ $i -lt $LAST ]]; then
                if [[ -f "$FISHER" ]]; then
                    echo "Found existing Fisher for task: $TASK"
                else
                    echo "Computing EWC Fisher for task: $TASK"
                    if [[ "$USE_LORA" == "1" ]]; then
                        FISHER_ARGS=("${MODEL_ARGS[@]}" "lora.init_adapter=$NEXT_ADAPTER")
                    else
                        FISHER_ARGS=("model.name_or_path=$NEXT_CHECKPOINT")
                    fi
                    launch \
                        "output_dir=$STAGE_DIR" \
                        "$@" \
                        "${FISHER_ARGS[@]}" \
                        "data.load_from_cache_file=true" \
                        "ewc.enable=true" \
                        "ewc.fisher_only=true" \
                        "ewc.prev_fisher_path=$PREV_FISHER"
                fi
                if [[ ! -f "$FISHER" ]]; then
                    echo "Fisher missing: $FISHER" >&2
                    exit 1
                fi
                PREV_FISHER="$FISHER"
            fi

            CURRENT_MODEL="$NEXT_CHECKPOINT"
            PREV_ADAPTER="$NEXT_ADAPTER"
            echo "Stage done: $TASK -> $STAGE_DIR"
        done

        echo "Continual learning (${METHOD_TAG}) completed."
        echo "Final checkpoint: $CURRENT_MODEL"
    ' bash "$BASE_MODEL" "$MODEL_PREFIX" "$RESUME_RUN_DIR" "$OUTPUT_ROOT" "$RUN_TAG" "$ACCELERATE_CONFIG" "$USE_LORA" "$METHOD_TAG" "$@"
