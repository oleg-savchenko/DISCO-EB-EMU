#!/bin/bash
#
# gpu_job_generate_jacobians_fast.sh — Compute dlog10P(k)/dtheta Jacobians
# with the FAST V7 method (shared-LU solver + 3 ODE lanes + analytic
# n_s/lnAs/z columns) — ~3.2x faster than gpu_job_generate_jacobians.sh.
# See emulator/training_data/generate_jacobians_fast.py and
# text_files/fast_jacobian_generation.md.
#
# All arguments after the script name are forwarded to the Python script.
# Auto-resumes from a partial output file; validates the first batch against
# stored Jacobians when the input dataset contains dlogPk_dtheta.
#
# OPTIONS (passed after script name to sbatch):
#   --data             PATH    Input dataset                [default: training_data_10k.npz]
#   --start            N       First sample index           [default: 0]
#   --count            N       Number of Jacobians          [default: 4096]
#   --batch-size       N       vmap batch size              [default: 64]
#   --checkpoint-every N       Save every N new samples     [default: 128]
#   --output           PATH    Output .npz chunk file       [default: jacobians_fast_{start}_{end}.npz]
#   --no-validate              Skip first-batch validation
#
# Timing estimates at bs=64 on A100 (~0.44 jac/s warm, benchmark job 24568788):
#   --count  4096  -> ~2.6 h
#   --count 10000  -> ~6.4 h
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # First 4096 Jacobians (default)
#   sbatch emulator/training_data/gpu_job_generate_jacobians_fast.sh
#
#   # Next chunk
#   sbatch emulator/training_data/gpu_job_generate_jacobians_fast.sh --start 4096
#
#   # Full 10k in one job
#   sbatch emulator/training_data/gpu_job_generate_jacobians_fast.sh --count 10000
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/training_data/generate_jacobians_fast.py "$@"
