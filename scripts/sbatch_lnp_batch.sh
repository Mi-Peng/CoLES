#!/bin/bash --login

#SBATCH --job-name=grad_norm
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --exclude=nid002922,nid002140
#SBATCH --output=/scratch/pawsey1015/pmi/llm_cl/output/slurm_logs_grad_norm/%x-%j.out
#SBATCH --error=/scratch/pawsey1015/pmi/llm_cl/output/slurm_logs_grad_norm/%x-%j.err

# Run one or more (MODEL, TASK, OUTPUT_JSONL) triples sequentially inside a single 1-GPU allocation.
# Usage:
#   sbatch scripts/sbatch_lnp_batch.sh MODEL1 TASK1 OUT1 [MODEL2 TASK2 OUT2 ...]

set -euo pipefail

if [[ $# -lt 3 ]] || (( $# % 3 != 0 )); then
    echo "Usage: sbatch $0 MODEL1 TASK1 OUT1 [MODEL2 TASK2 OUT2 ...]" >&2
    exit 1
fi

module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"

srun --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 \
    singularity exec \
    --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
    /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -euo pipefail
        source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
        cd /scratch/pawsey1015/pmi/llm_cl/src
        while [[ $# -ge 3 ]]; do
            MODEL="$1"
            TASK="$2"
            OUT_JSONL="$3"
            shift 3
            SUMMARY_JSON="${OUT_JSONL%.jsonl}.summary.json"
            if [[ -f "$SUMMARY_JSON" ]]; then
                echo "[SKIP] Already completed: $SUMMARY_JSON"
                continue
            fi
            echo "=== [START] $(date -Is) | model=$MODEL | task=$TASK | out=$OUT_JSONL ==="
            python -m llm_cl.workstation.gradient_probe.length-normalized-plasticity "$MODEL" "$TASK" "$OUT_JSONL"
            echo "=== [DONE]  $(date -Is) | task=$TASK ==="
        done
    ' bash "$@"
