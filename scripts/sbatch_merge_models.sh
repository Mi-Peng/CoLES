#!/bin/bash --login

#SBATCH --job-name=merge_models
#SBATCH --account=pawsey1015
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Uniform model soup + task arithmetic of N checkpoints of one base model (CPU only).
# Writes <OUT_ROOT>/<NAME>_soup and <OUT_ROOT>/<NAME>_ta<lam> (each .../checkpoint_final/model4inference).
# Usage: sbatch [--export=ALL,TA_LAMBDAS="0.5 1.0",NO_SOUP=1] $0 BASE_MODEL NAME OUT_ROOT MODEL_DIR1 MODEL_DIR2 ...

set -euo pipefail
if [[ $# -lt 5 ]]; then
    echo "Usage: sbatch $0 BASE_MODEL NAME OUT_ROOT MODEL_DIR1 MODEL_DIR2 ..." >&2
    exit 1
fi
BASE_MODEL="$1"; NAME="$2"; OUT_ROOT="$3"; shift 3
TA_LAMBDAS="${TA_LAMBDAS:-0.5}"
EXTRA=()
if [[ "${NO_SOUP:-0}" == "1" ]]; then
    EXTRA+=(--no_soup)    # only the TA models; leaves an existing <NAME>_soup untouched
fi

export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
cd /scratch/pawsey1015/pmi/llm_cl/src
/software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python -m llm_cl.workstation.model_merge.merge_models \
    --base "$BASE_MODEL" --name "$NAME" --out_root "$OUT_ROOT" --ta_lambdas $TA_LAMBDAS "${EXTRA[@]}" --models "$@"
