#!/bin/bash --login

#SBATCH --job-name=prepare-datasets
#SBATCH --account=pawsey1015
#SBATCH --partition=highmem
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=prepare-datasets-%j.log

set -e

module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
mkdir -p $TMPDIR


# singularity exec \
#     /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
#     bash -c '
#         set -e
#         source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
#         cd /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation
#         cd code
#         python -u code_task.py
#     '

singularity exec \
      --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
      /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
      bash -c '
            set -e
            source /llm_train/bin/activate
            export VIRTUAL_ENV=/llm_train
            export PATH="$VIRTUAL_ENV/bin:$PATH"
            python -m pip install datasketch
            cd /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/workstation
            cd code
            python -u code_task.py
      '