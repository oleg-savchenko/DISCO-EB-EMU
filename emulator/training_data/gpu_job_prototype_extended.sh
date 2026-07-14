#!/bin/bash
#
# gpu_job_prototype_extended.sh — Validate the fast-Jacobian tricks on the
# extended 9-parameter space (w0, wa, mnu added). Correctness vs FD ground
# truth first, then production-shape timing.
#
#   sbatch emulator/training_data/gpu_job_prototype_extended.sh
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

echo "===== phase 1: correctness vs FD (9 params) ====="
srun python3 emulator/training_data/prototype_extended_params.py \
    --nk 4 --kmin 1e-3 --kmax 1.0 --batch 1 --fd

echo "===== phase 2: production-shape timing (9 params) ====="
srun python3 emulator/training_data/prototype_extended_params.py \
    --nk 420 --kmin 1e-5 --kmax 10.0 --batch 8 --bench
