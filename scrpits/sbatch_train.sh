#!/bin/bash --login

#SBATCH --account=pawsey1015-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00

export NUM_GPUS_FROM_SLURM=$SLURM_GPUS_ON_NODE
echo "Detected GPUs from SLURM: $NUM_GPUS_FROM_SLURM"

# Load modules
module load rocm/6.3.0

cd /scratch/pawsey1015/pmi/llm_cl

source activate llm

NUM_GPUS=${NUM_GPUS_FROM_SLURM:-1}
accelerate launch \
    --mixed_precision bf16 \
    --num_machines 1 \
    --num_processes $NUM_GPUS \
    --dynamo_backend no \
    /scratch/pawsey1015/pmi/llm_cl/src/llm_cl/train.py \
    num_gpus=$NUM_GPUS \
    "$@" 