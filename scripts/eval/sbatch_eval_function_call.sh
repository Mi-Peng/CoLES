#!/bin/bash --login
#SBATCH --job-name=eval_function_call
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=2:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail

export NUM_GPUS_FROM_SLURM=$SLURM_GPUS_ON_NODE
echo "Detected GPUs from SLURM: $NUM_GPUS_FROM_SLURM"

# Load modules
module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
mkdir -p $TMPDIR

export NUM_GPUS="${NUM_GPUS_FROM_SLURM:-1}"


EVAL_DIR="$(realpath "${1:?please provide output directory as the first argument}")"
LM_EVAL_HARNESS_MODEL_PATH="${2:-${EVAL_DIR}/checkpoint_final/model4inference}"
LM_EVAL_HARNESS_OUTPUT_PATH="${EVAL_DIR}/function_call/function_call.json"

export HF_ALLOW_CODE_EVAL=1
srun --nodes=1 --ntasks=1 \
    --cpus-per-task="$((8 * NUM_GPUS))" \
    --gres="gpu:${NUM_GPUS}" \
    singularity exec /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -e
        source /scratch/pawsey1015/pmi/my_venv/llm_eval/bin/activate

        exec accelerate launch \
            --num_machines 1 \
            --num_processes "$3" \
            --main_process_port 0 \
            -m lm_eval \
            --config /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/eval/lm_eval_config/eval_BFCL_v4.yaml \
            --model_args "pretrained=$1,dtype=bfloat16" \
            --output_path "$2"
    ' bash "$LM_EVAL_HARNESS_MODEL_PATH" "$LM_EVAL_HARNESS_OUTPUT_PATH" "$NUM_GPUS"