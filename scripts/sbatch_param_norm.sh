#!/bin/bash --login
#SBATCH --job-name=param_norm
#SBATCH --account=pawsey1015
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Parameter norms for a list of checkpoints (CPU only).
# Usage: sbatch scripts/sbatch_param_norm.sh JOB_LIST
#   JOB_LIST: one line per checkpoint, "MODEL_DIR OUTPUT_JSON REFERENCE_DIR" ("-" for no reference)

set -euo pipefail
JOB_LIST="$(realpath "${1:?please give the job list}")"

module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

srun --nodes=1 --ntasks=1 --cpus-per-task=8 \
    singularity exec \
    --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
    /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -euo pipefail
        source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
        cd /scratch/pawsey1015/pmi/llm_cl/src
        while read -r model output reference; do
            [[ -z "$model" ]] && continue
            echo "== $model"
            if [[ "$reference" == "-" ]]; then
                python -m llm_cl.workstation.gradient_probe.param_norm "$model" "$output"
            else
                python -m llm_cl.workstation.gradient_probe.param_norm "$model" "$output" --reference "$reference"
            fi
        done < "$1"
    ' bash "$JOB_LIST"
