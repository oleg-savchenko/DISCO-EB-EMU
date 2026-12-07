#!/bin/bash
#
# gpu_job_generate_jacobians.sh — Compute dlog10P(k)/dtheta Jacobians for a
# slice of the DISCO-EB training dataset.
#
# All arguments after the script name are forwarded to generate_jacobians.py.
# The script auto-resumes from a partial output file if one exists.
#
# OPTIONS (passed after script name to sbatch):
#   --data             PATH    Input dataset                [default: training_data_10k.npz]
#   --start            N       First sample index           [default: 0]
#   --count            N       Number of Jacobians          [default: 4096]
#   --batch-size       N       vmap batch size              [default: 8]
#   --checkpoint-every N       Save every N new samples     [default: 128]
#   --output           PATH    Output .npz chunk file       [default: jacobians_{start}_{end}.npz]
#
# Timing estimates at bs=8 on A100 (~0.14 jac/s):
#   --count  4096  → ~8.3 h
#   --count 10000  → ~20 h
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # First 4096 Jacobians (default)
#   sbatch emulator/training_data/gpu_job_generate_jacobians.sh
#
#   # Next chunk
#   sbatch emulator/training_data/gpu_job_generate_jacobians.sh --start 4096
#
#   # Full 10k in one 24h job
#   sbatch emulator/training_data/gpu_job_generate_jacobians.sh --count 10000
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=15:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs
mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/emulator/training_data

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/training_data/generate_jacobians.py "$@"
