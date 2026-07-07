#!/bin/bash
#
# gpu_job_prototype_fast_jacobians.sh — Benchmark faster-Jacobian variants at
# production shape (420 k-modes, batch of 8 cosmologies) on A100.
# See prototype_fast_jacobians.py for the variant definitions.
#
#   sbatch emulator/training_data/gpu_job_prototype_fast_jacobians.sh
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/training_data/prototype_fast_jacobians.py \
    --bench --with-baseline \
    --nk 420 --kmin 1e-5 --kmax 10.0 \
    --batch 8 --max-steps 2048 "$@"
