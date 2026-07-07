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
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Default sweep
#   sbatch emulator/training_data/gpu_job_benchmark_jacobians.sh
#
#   # Custom sizes
#   sbatch emulator/training_data/gpu_job_benchmark_jacobians.sh --sizes 4 8 16 32
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/emulator/training_data

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/training_data/benchmark_jacobians.py "$@"
