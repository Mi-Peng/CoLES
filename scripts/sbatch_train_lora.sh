#!/bin/bash --login

#SBATCH --job-name=sft_lora_training
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sbatch $0 BASE_MODEL TASK [training overrides, e.g. lora.r=8 ...]" >&2
    exit 1
fi

BASE_MODEL="$1"
TASK="$2"
shift 2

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

case "$TASK" in
    math|translation|function_call|clinical_diagnosis|code|safety|planning|mt|joint)
        ;;
    *)
        echo "Unsupported task: $TASK" >&2
        exit 1
        ;;
esac


# LoRA SFT: the adapter is trained on the base model; r / alpha / dropout come from the task yaml
# (lora section) unless overridden. checkpoint_final/model4inference holds the merged model.
RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/pawsey1015/pmi/llm_cl/output/sft/lora/sft_lora_lr1e-4}"
OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL_PREFIX}_lora_${TASK}_${RUN_ID}"


export NUM_GPUS="${SLURM_GPUS_ON_NODE:-1}"
echo "Detected GPUs from SLURM: $NUM_GPUS"
echo "Model: $BASE_MODEL"
echo "Task: $TASK"
echo "Output directory: $OUTPUT_DIR"

# Load modules
module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3
export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
mkdir -p $TMPDIR


srun --nodes=1 --ntasks=1 \
    --cpus-per-task="$((8 * NUM_GPUS))" \
    --gres="gpu:${NUM_GPUS}" \
    singularity exec \
    --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
    /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -euo pipefail

        BASE_MODEL="$1"
        OUTPUT_DIR="$2"
        TASK="$3"
        TRAIN_NUM_GPUS="$4"
        shift 4

        source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
        cd /scratch/pawsey1015/pmi/llm_cl/src/llm_cl
        accelerate launch \
            --config_file /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/configs/accelerate/accelerate_zero2.yaml \
            --num_processes "$TRAIN_NUM_GPUS" \
            --main_process_port "$((20000 + SLURM_JOB_ID % 20000))" \
            /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train.py \
            --config-name "$TASK" \
            "num_gpus=$TRAIN_NUM_GPUS" \
            "model.name_or_path=$BASE_MODEL" \
            "tokenizer.name_or_path=$BASE_MODEL" \
            "output_dir=$OUTPUT_DIR" \
            "$@" \
            "lora.enable=true"
    ' bash "$BASE_MODEL" "$OUTPUT_DIR" "$TASK" "$NUM_GPUS" "$@"