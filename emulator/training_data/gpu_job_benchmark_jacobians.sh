#!/bin/bash
#
# gpu_job_benchmark_jacobians.sh — Benchmark jacfwd(DISCO-EB) Jacobian throughput
#
# Runs benchmark_jacobians.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS (passed after script name to sbatch):
#   --sizes        N [N ...]  Batch sizes to sweep              [default: 1 2 4 8 16 32 64]
#   --target-sizes N [N ...]  Target N values to extrapolate to [default: 1000 5000 10000 20000 50000]
#   --num-k        N          Number of log-spaced k modes       [default: 420]
#   --k-min        FLOAT      Minimum k [h/Mpc]                  [default: 1e-5]
#   --k-max        FLOAT      Maximum k [h/Mpc]                  [default: 10.0]
#   --seed         N          Random seed for LHS sampling       [default: 42]
#   --output       PATH       Output CSV path (plots saved alongside)
#                             [default: ./emulator/training_data/benchmark_jacobians.csv]
#
# Outputs saved after EVERY completed batch size (partial runs are safe):
#   benchmark_jacobians.csv          — batch_size, compile_s, mean_batch_s, jacs_per_s
#   benchmark_jacobians.png          — throughput vs batch size (log-log)
#   benchmark_jacobians_analysis.csv — predicted times for target N values
#   benchmark_jacobians_analysis.png — 2-panel time + throughput vs batch size
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Default sweep
#   sbatch emulator/training_data/gpu_job_benchmark_jacobians.sh
#
#   # Custom sizes
#   sbatch emulator/training_data/gpu_job_benchmark_jacobians.sh --sizes 4 8 16 32
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=04:00:00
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
$PY emulator/training_data/benchmark_jacobians.py "$@"
