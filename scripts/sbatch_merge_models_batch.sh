#!/bin/bash --login

#SBATCH --job-name=merge_models_batch
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Runs many merges (llm_cl.workstation.model_merge.merge_models, CPU only) one after another in one job,
# e.g. on gpu-dev when the work partition queue is long. The GPUs are only requested for the node's memory share.
# LIST: TSV, one merge per line: BASE_MODEL <tab> NAME <tab> OUT_ROOT <tab> comma-separated model dirs
# Usage: sbatch [--export=ALL,TA_LAMBDAS="0.1 0.25 0.5",NO_SOUP=0] $0 LIST
# A failed merge is reported and skipped; the job exits non-zero at the end if any failed.

set -uo pipefail
LIST="${1:?usage: sbatch $0 LIST}"
TA_LAMBDAS="${TA_LAMBDAS:-0.5}"
EXTRA=()
if [[ "${NO_SOUP:-0}" == "1" ]]; then
    EXTRA+=(--no_soup)
fi
if [[ "${NO_TA:-0}" == "1" ]]; then
    EXTRA+=(--no_ta)
fi
if [[ "${DARE_SOUP:-0}" == "1" ]]; then
    EXTRA+=(--dare_soup)
fi
if [[ -n "${DARE_PS:-}" ]]; then
    EXTRA+=(--dare_ps $DARE_PS)
fi
if [[ -n "${DARE_LAMBDAS:-}" ]]; then
    EXTRA+=(--dare_lambdas $DARE_LAMBDAS)
fi
if [[ -n "${DARE_SEED:-}" ]]; then
    EXTRA+=(--dare_seed "$DARE_SEED")
fi

export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-32}"
PY=/software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python
cd /scratch/pawsey1015/pmi/llm_cl/src

failed=0
while IFS=$'\t' read -r base name out_root models; do
    [[ -z "$base" || "$base" == \#* ]] && continue
    IFS=, read -ra M <<< "${models%,}"
    echo "=== $(date '+%F %T') $name -> $out_root (${#M[@]} models)"
    if ! "$PY" -m llm_cl.workstation.model_merge.merge_models --base "$base" --name "$name" --out_root "$out_root" \
            --ta_lambdas $TA_LAMBDAS "${EXTRA[@]}" --models "${M[@]}"; then
        echo "!!! FAILED: $name -> $out_root" >&2
        failed=$((failed + 1))
    fi
done < "$LIST"
echo "=== $(date '+%F %T') done, failed=$failed"
exit $(( failed > 0 ))
