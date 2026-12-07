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
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=01:30:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/training_data/benchmark_jacobians_fast.py "$@"
