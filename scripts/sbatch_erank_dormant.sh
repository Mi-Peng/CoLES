#!/bin/bash --login

#SBATCH --job-name=rep_plast
#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --exclude=nid002922,nid002140
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Representation Effective Rank + Dormant Neuron (s_i) probe on answer tokens (one GPU).
# Usage: sbatch scripts/sbatch_erank_dormant.sh MODEL OUT_DIR [extra args]

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sbatch $0 MODEL OUT_DIR [extra args]" >&2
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
        exec python -m llm_cl.workstation.gradient_probe.erank_dormant_plasticity "$@"
    ' bash "$@"
