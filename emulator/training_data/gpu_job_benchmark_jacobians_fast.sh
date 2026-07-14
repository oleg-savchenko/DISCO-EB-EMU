#!/bin/bash
#
# gpu_job_benchmark_jacobians_fast.sh — Determine the optimal vmap batch size
# for the FAST V7 Jacobian generator (generate_jacobians_fast.py) and
# extrapolate total generation time. Two runs per batch size: one compile
# (first call) + one warmed-up run on different samples.
# See emulator/training_data/benchmark_jacobians_fast.py.
#
# OPTIONS (passed after script name to sbatch):
#   --sizes        N [N ...]   Batch sizes to sweep        [default: 8 16 32 64 128]
#   --target-sizes N [N ...]   Dataset sizes to project    [default: 1000 5000 10000 20000 50000]
#   --output       PATH        Output CSV                  [default: benchmark_jacobians_fast.csv]
#
# EXAMPLES:
#   sbatch emulator/training_data/gpu_job_benchmark_jacobians_fast.sh
#   sbatch emulator/training_data/gpu_job_benchmark_jacobians_fast.sh --sizes 16 32 64
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/training_data/benchmark_jacobians_fast.py "$@"
