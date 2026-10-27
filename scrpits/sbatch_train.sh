#!/bin/bash --login

#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=training-%j.log

export NUM_GPUS_FROM_SLURM=$SLURM_GPUS_ON_NODE
echo "Detected GPUs from SLURM: $NUM_GPUS_FROM_SLURM"

# Load modules
module load rocm/6.3.0
module load pawseyenv/2025.08
module load pytorch/2.7.1-rocm6.3.3

export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
mkdir -p $TMPDIR

export NUM_GPUS="${NUM_GPUS_FROM_SLURM:-1}"

srun singularity exec \
    --overlay /software/projects/pawsey1015/pmi/venvs_sqsh/llm_train.sqsh \
    /software/setonix/2025.08/containers/sifs/quay.io/pawsey/pytorch/2.7.1-rocm6.3.3/quay.io-pawsey-pytorch-2.7.1-rocm6.3.3-sha256:c595ccd9bd0dcb2809b543b9db6520a148881763213ea51b38780e93ab2ae08a.sif \
    bash -c '
        set -e
        source /scratch/pawsey1015/pmi/my_venv/llm_train/bin/activate
        cd /scratch/pawsey1015/pmi/llm_cl/src/llm_cl
        accelerate launch \
            --mixed_precision bf16 \
            --num_machines 1 \
            --num_processes $NUM_GPUS \
            --dynamo_backend no \
            /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train.py \
            num_gpus=$NUM_GPUS \
            "$@" 
    ' bash "$@"