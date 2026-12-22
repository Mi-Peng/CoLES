#!/bin/bash --login

#SBATCH --job-name=ema_traj
#SBATCH --account=pawsey1015
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Single-pass streaming post-hoc Trajectory EMA for one (mode, model) across all requested betas.
# Usage:
#   sbatch sbatch_ema_trajectory.sh <mode:full|lora> <run_dir> <base_or_none> <out_root> <name> <beta1> [beta2 ...]

set -euo pipefail

MODE="${1:?usage: $0 <full|lora> <run_dir> <base_or_none> <out_root> <name> <betas...>}"
RUN_DIR="${2:?missing run_dir}"
BASE="${3:?missing base_or_none}"
OUT_ROOT="${4:?missing out_root}"
NAME="${5:?missing name}"
shift 5
BETAS=("$@")
if [[ ${#BETAS[@]} -eq 0 ]]; then
    BETAS=(0.9 0.95 0.99)
fi

export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
PY=/software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python
cd /scratch/pawsey1015/pmi/llm_cl/src

ARGS=(
    --mode "$MODE"
    --run_dir "$RUN_DIR"
    --out_root "$OUT_ROOT"
    --name "$NAME"
    --betas "${BETAS[@]}"
)
if [[ "$MODE" == "lora" ]]; then
    ARGS+=(--base "$BASE")
fi

echo "=== $(date '+%F %T') EMA [$MODE] $NAME -> $OUT_ROOT (betas: ${BETAS[*]}) ==="
"$PY" -m llm_cl.workstation.model_merge.ema_trajectory "${ARGS[@]}"
echo "=== $(date '+%F %T') finished $NAME [$MODE] ==="
