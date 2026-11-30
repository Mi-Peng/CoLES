#!/bin/bash --login

#SBATCH --job-name=continual_learning_replay
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Continual learning with experience replay.
# Stage k trains on all of task k's data mixed with REPLAY_RATIO of the training data of every
# earlier task 1..k-1 (each replay subset is a random sample drawn with REPLAY_SEED, so the same
# subset of a task is replayed at every later stage). The mixture is shuffled together and trained
# for one epoch, so the learning-rate schedule spans the whole mixture. Stage 1 has nothing to replay.
#
#   METHOD=full : stage k starts from stage k-1's checkpoint_final/model4inference (as sbatch_cl.sh)
#   METHOD=lora : SeqLoRA, every stage starts from BASE_MODEL and keeps training the previous
#                 stage's adapter (as sbatch_cl_lora.sh)
#
# Usage:
#   sbatch [--export=OUTPUT_ROOT=<dir>,REPLAY_SEED=<int>] $0 BASE_MODEL METHOD REPLAY_RATIO \
#       [RESUME_RUN_DIR] [training overrides...]
#   REPLAY_RATIO : fraction of each earlier task's training set, e.g. 0.01 for 1% (0 = no replay)
#   RESUME_RUN_DIR: an existing run directory to continue (pass "" to give overrides without resuming)
# Output: OUTPUT_ROOT (default output/cl_replay or output/cl_lora_replay)/
#         <model>[_lora]_replay<ratio>_<date>/01_safety ... 06_code

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: sbatch $0 BASE_MODEL METHOD(full|lora) REPLAY_RATIO [RESUME_RUN_DIR] [training overrides...]" >&2
    exit 1
fi
BASE_MODEL="$1"
METHOD="$2"
REPLAY_RATIO="$3"
RESUME_RUN_DIR="${4:-}"
shift 3
if [[ $# -gt 0 ]]; then
    shift
fi
if [[ "$METHOD" != "full" && "$METHOD" != "lora" ]]; then
    echo "METHOD must be full or lora, got: $METHOD" >&2
    exit 1
fi
if ! awk -v r="$REPLAY_RATIO" 'BEGIN { exit !(r ~ /^[0-9.eE+-]+$/ && r >= 0 && r <= 1) }'; then
    echo "REPLAY_RATIO must be a number in [0, 1], got: $REPLAY_RATIO" >&2
    exit 1
fi
REPLAY_SEED="${REPLAY_SEED:-42}"
case "$BASE_MODEL" in
    Qwen/Qwen3-1.7B-Base)   MODEL_PREFIX="qwen1.7b" ;;
    Qwen/Qwen3-4B-Base)     MODEL_PREFIX="qwen4b" ;;
    meta-llama/Llama-3.2-1B) MODEL_PREFIX="llama1b" ;;
    meta-llama/Llama-3.2-3B) MODEL_PREFIX="llama3b" ;;
    meta-llama/Llama-3.1-8B) MODEL_PREFIX="llama8b" ;;
    *)
        echo "Unsupported model: $BASE_MODEL" >&2
        exit 1
        ;;
esac
if [[ "$METHOD" == "full" ]]; then
    OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/pawsey1015/pmi/llm_cl/output/cl_replay}"
else
    OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/pawsey1015/pmi/llm_cl/output/cl_lora_replay}"
fi
export HF_DATASETS_CACHE="/scratch/pawsey1015/pmi/.cache/hf_datasets_jobs/${SLURM_JOB_ID}"
mkdir -p "$HF_DATASETS_CACHE"

export NUM_GPUS="${SLURM_GPUS_ON_NODE:-1}"
echo "Detected GPUs from SLURM: $NUM_GPUS"
echo "Method: $METHOD, replay ratio: $REPLAY_RATIO, replay seed: $REPLAY_SEED"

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
        METHOD="$5"
        REPLAY_RATIO="$6"
        REPLAY_SEED="$7"
        shift 7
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
            SUFFIX=""
            [[ "$METHOD" == "lora" ]] && SUFFIX="_lora"
            RUN_DIR="${OUTPUT_ROOT}/${MODEL_PREFIX}${SUFFIX}_replay${REPLAY_RATIO}_${RUN_ID}"
            mkdir -p "$RUN_DIR"
        fi
        echo "Run directory: $RUN_DIR"

        TASKS=(safety math function_call translation planning code)
        replay_on=$(awk -v r="$REPLAY_RATIO" "BEGIN { print (r > 0) ? 1 : 0 }")

        CURRENT_MODEL="$BASE_MODEL"     # full: the model the next stage starts from
        PREV_ADAPTER=""                 # lora: the adapter the next stage keeps training
        for i in "${!TASKS[@]}"; do
            TASK="${TASKS[$i]}"

            printf -v STAGE_NAME "%02d_%s" "$((i + 1))" "$TASK"
            STAGE_DIR="${RUN_DIR}/${STAGE_NAME}"
            NEXT_CHECKPOINT="${STAGE_DIR}/checkpoint_final/model4inference"
            NEXT_ADAPTER="${STAGE_DIR}/checkpoint_final/adapter"

            # Data for this stage: the current task in full (dataset order, as in sbatch_cl.sh) plus a
            # REPLAY_SEED-sampled REPLAY_RATIO of each earlier task. The whole list replaces
            # data.dataset of the task yaml (OmegaConf cannot append to a list from the command line).
            DATA_ARGS=()
            if [[ "$replay_on" == 1 && "$i" -gt 0 ]]; then
                # hf_dataset_kwargs per task: cl-planning also holds eval sets, so its training data
                # is the "train" config (as in planning.yaml); the other repos have a single config.
                hf_kwargs() { if [[ "$1" == planning ]]; then echo "{path: hfpengmi0041/cl-$1, name: train, split: train}"; else echo "{path: hfpengmi0041/cl-$1, split: train}"; fi; }
                entries=()
                for j in $(seq 0 "$((i - 1))"); do
                    t="${TASKS[$j]}"
                    entries+=("{name: hfpengmi0041/cl-${t}, data_ratio: ${REPLAY_RATIO}, sample_seed: ${REPLAY_SEED}, hf_dataset_kwargs: $(hf_kwargs "$t")}")
                done
                entries+=("{name: hfpengmi0041/cl-${TASK}, data_ratio: 1.0, sample_seed: null, hf_dataset_kwargs: $(hf_kwargs "$TASK")}")
                DATA_ARGS=("data.dataset=[$(IFS=,; echo "${entries[*]}")]")
            fi

            if [[ "$METHOD" == "full" ]]; then
                done_already=$([[ -f "${NEXT_CHECKPOINT}/config.json" ]] && echo 1 || echo 0)
                STAGE_ARGS=("model.name_or_path=$CURRENT_MODEL")
            else
                done_already=$([[ -f "${NEXT_CHECKPOINT}/config.json" && -f "${NEXT_ADAPTER}/adapter_config.json" ]] && echo 1 || echo 0)
                STAGE_ARGS=("model.name_or_path=$BASE_MODEL" "lora.enable=true")
                if [[ -n "$PREV_ADAPTER" ]]; then
                    STAGE_ARGS+=("lora.init_adapter=$PREV_ADAPTER")
                fi
            fi

            if [[ "$done_already" == 1 ]]; then
                echo "Found existing checkpoint for task: $TASK"
            else
                # An unfinished stage (e.g. from a job that failed or timed out) blocks a rerun, since
                # train.py refuses an existing output_dir: move it aside instead of deleting it.
                if [[ -e "$STAGE_DIR" ]]; then
                    INCOMPLETE="${STAGE_DIR}.incomplete_$(date +%Y%m%d-%H%M%S)"
                    echo "Moving unfinished stage $STAGE_DIR -> $INCOMPLETE"
                    mv "$STAGE_DIR" "$INCOMPLETE"
                fi
                echo "Starting task: $TASK"
                echo "Input: $([[ "$METHOD" == "full" ]] && echo "$CURRENT_MODEL" || echo "$BASE_MODEL + adapter ${PREV_ADAPTER:-<new>}")"
                if [[ ${#DATA_ARGS[@]} -gt 0 ]]; then
                    echo "Replay: ${REPLAY_RATIO} of ${TASKS[*]:0:$i} (seed ${REPLAY_SEED})"
                fi
                echo "Output directory: $STAGE_DIR"

                accelerate launch \
                    --config_file /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/configs/accelerate/accelerate_zero2.yaml \
                    --num_processes "$NUM_GPUS" \
                    --main_process_port "$((20000 + SLURM_JOB_ID % 20000))" \
                    /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train.py \
                    --config-name "$TASK" \
                    "${MODEL_OVERRIDES[@]}" \
                    "num_gpus=$NUM_GPUS" \
                    "output_dir=$STAGE_DIR" \
                    "save_steps=100" \
                    "$@" \
                    "${STAGE_ARGS[@]}" \
                    "${DATA_ARGS[@]}"
            fi

            if [[ ! -f "${NEXT_CHECKPOINT}/config.json" ]]; then
                echo "Checkpoint missing or incomplete: $NEXT_CHECKPOINT" >&2
                exit 1
            fi
            if [[ "$METHOD" == "full" ]]; then
                CURRENT_MODEL="$NEXT_CHECKPOINT"
            else
                if [[ ! -f "${NEXT_ADAPTER}/adapter_config.json" ]]; then
                    echo "Adapter missing or incomplete: $NEXT_ADAPTER" >&2
                    exit 1
                fi
                PREV_ADAPTER="$NEXT_ADAPTER"
            fi
            echo "Stage $STAGE_NAME done"
        done

        echo "Continual learning with replay completed: $RUN_DIR"
    ' bash "$BASE_MODEL" "$MODEL_PREFIX" "$RESUME_RUN_DIR" "$OUTPUT_ROOT" "$METHOD" "$REPLAY_RATIO" "$REPLAY_SEED" "$@"
