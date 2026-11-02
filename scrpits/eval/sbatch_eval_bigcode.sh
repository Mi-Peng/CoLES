#!/bin/bash --login
#SBATCH --job-name=bigcode_evaluation
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail


EVAL_DIR="$(realpath "${1:?please provide output directory as the first argument}")"

# 1. inference using lm-eval-harness
module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3
PYTORCH_SIF_PATH="/software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif"
LM_EVAL_HARNESS_MODEL_PATH="${2:-${EVAL_DIR}/checkpoint_final/model4inference}"
LM_EVAL_HARNESS_OUTPUT_DIR="${EVAL_DIR}/code/bigcode/predictions"
LM_EVAL_HARNESS_OUTPUT_PATH="${LM_EVAL_HARNESS_OUTPUT_DIR}/results.json"
mkdir -p "$LM_EVAL_HARNESS_OUTPUT_DIR"

if compgen -G "${LM_EVAL_HARNESS_OUTPUT_DIR}/samples_bigcodebench_instruct_predict_*.jsonl" > /dev/null; then
    echo "Existing samples found; skipping inference."
else
    singularity exec \
        "${PYTORCH_SIF_PATH}" \
        bash -c '
            set -e
            source /scratch/pawsey1015/pmi/my_venv/llm_eval/bin/activate
            exec lm-eval --config /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/eval/lm_eval_config/eval_code_bigcode.yaml \
            --model_args "pretrained=$1,dtype=bfloat16" \
            --output_path "$2"
        ' bash "$LM_EVAL_HARNESS_MODEL_PATH" "$LM_EVAL_HARNESS_OUTPUT_PATH"
fi




# 2. reoriganize, sanitize, evaluate using the bigcode sif
module unload singularity
module load singularity/4.1.0-nohost

unset LD_PRELOAD
unset SINGULARITYENV_LD_PRELOAD
unset APPTAINERENV_LD_PRELOAD

BIGCODE_ENV_DIR="/scratch/pawsey1015/pmi/my_venv/bigcode_sif"
BIGCODE_SIF_PATH="${BIGCODE_ENV_DIR}/bigcodebench-evaluate.sif"
BIGCODE_PYTHON_PATH="/scratch/pawsey1015/pmi/llm_cl/src/llm_cl/eval/eval_bigcode.py"

JOB_TMP="${BIGCODE_ENV_DIR}/tmp_jobs/${SLURM_JOB_ID}"
mkdir -p \
    "${JOB_TMP}/tmp" \
    "${JOB_TMP}/var_tmp" \
    "${BIGCODE_ENV_DIR}/cache/fontconfig" \
    "${BIGCODE_ENV_DIR}/cache/matplotlib" \
    "${BIGCODE_ENV_DIR}/hf_cache" \
    "${BIGCODE_ENV_DIR}/nltk_data"

singularity exec \
    --cleanenv \
    --containall \
    --no-mount /etc/localtime \
    --bind "${EVAL_DIR}:/data" \
    --bind "${BIGCODE_PYTHON_PATH}:/eval_bigcode.py:ro" \
    --bind "${BIGCODE_ENV_DIR}/cache:/cache" \
    --bind "${BIGCODE_ENV_DIR}/hf_cache:/hf_cache" \
    --bind "${BIGCODE_ENV_DIR}/nltk_data:/nltk_data" \
    --bind "${BIGCODE_ENV_DIR}/nltk_data:${HOME}/nltk_data" \
    --bind "${JOB_TMP}/tmp:/tmp" \
    --bind "${JOB_TMP}/var_tmp:/var/tmp" \
    --pwd /data \
    --env LD_PRELOAD= \
    --env TZ=UTC \
    --env TMPDIR=/tmp \
    --env HF_HOME=/hf_cache \
    --env XDG_CACHE_HOME=/cache \
    --env MPLCONFIGDIR=/cache/matplotlib \
    --env NLTK_DATA=/nltk_data \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    "$BIGCODE_SIF_PATH" \
    python /eval_bigcode.py /data