#!/bin/bash
#
# gpu_job_benchmark_projections.sh — Time full Jacobians/Hessians of
# log10 P(k) through DISCO-EB against their random projections (J·v, H·v,
# v1ᵀHv2 via jvp). Compile run and warmed-up runs reported separately.
# See emulator/training_data/benchmark_derivative_projections.py.
#
#   sbatch emulator/training_data/gpu_job_benchmark_projections.sh
#   sbatch emulator/training_data/gpu_job_benchmark_projections.sh --nk-sub 420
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
srun python3 emulator/training_data/benchmark_derivative_projections.py "$@"
