#!/bin/bash
#
# gpu_job_benchmark.sh — Sweep batch sizes and measure DISCO-EB P(k) throughput
#
# Runs emulator/benchmark_batch_size.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS (passed after script name to sbatch):
#   --sizes        N [N ...]  Batch sizes to sweep                  [default: 1 2 4 8 16 32 64 128 256 500]
#   --total-sims   N          Fixed cosmologies timed per size       [default: 500]
#   --num-k        N          Number of log-spaced k modes           [default: 420]
#   --k-min        FLOAT      Minimum k [h/Mpc]                      [default: 1e-5]
#   --k-max        FLOAT      Maximum k [h/Mpc]                      [default: 10.0]
#   --seed         N          Random seed for LHS sampling           [default: 42]
#   --output       PATH       Output CSV path (plot saved alongside) [default: ./emulator/training_data/benchmark_results.csv]
#
# Outputs saved to ./emulator/training_data/:
#   benchmark_results.csv    — batch_size, n_batches, compile_s, total_s, mean_batch_s, spectra_per_s
#   benchmark_results.png    — throughput vs batch size (log-log), peak annotated
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Default sweep (sizes 1..500, 500 timed sims each)
#   sbatch emulator/training_data/gpu_job_benchmark.sh
#
#   # Focus on larger sizes only
#   sbatch emulator/training_data/gpu_job_benchmark.sh --sizes 64 128 256 512 1000
#
#   # More timed sims for better statistics
#   sbatch emulator/training_data/gpu_job_benchmark.sh --total-sims 2000
#
#   # Quick CPU sanity check (tiny k-grid, run locally without sbatch)
#   python3 emulator/training_data/benchmark_batch_size.py --sizes 1 2 4 --total-sims 4 --num-k 10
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
srun python3 emulator/training_data/benchmark_batch_size.py "$@"
