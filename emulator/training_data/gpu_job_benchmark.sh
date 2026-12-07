#!/bin/bash
#
# gpu_job_benchmark.sh — Sweep batch sizes and measure DISCO-EB P(k) throughput
#
# Runs emulator/training_data/benchmark_batch_size.py on a single A100 GPU node.
# Runs exactly 2 batches per batch size (1 JIT warm-up + 1 timed).
# After each batch size the results are flushed to disk (partial runs are usable).
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS (passed after script name to sbatch):
#   --sizes         N [N ...]  Batch sizes to sweep          [default: 1 2 4 8 16 32 64 128 256 512]
#   --target-sizes  N [N ...]  Target dataset sizes for extrapolation  [default: 1000 5000 10000 20000 50000]
#   --num-k         N          Number of log-spaced k modes  [default: 420]
#   --k-min         FLOAT      Minimum k [h/Mpc]             [default: 1e-5]
#   --k-max         FLOAT      Maximum k [h/Mpc]             [default: 10.0]
#   --seed          N          Random seed for LHS sampling  [default: 42]
#   --output        PATH       Output CSV path (plots saved alongside)  [default: ./emulator/training_data/benchmark_results.csv]
#
# Outputs saved to ./emulator/training_data/ (stem = --output without .csv):
#   benchmark_results.csv           — batch_size, compile_s, mean_batch_s, spectra_per_s
#   benchmark_results.png           — throughput vs batch size (log-log), peak annotated
#   benchmark_results_analysis.csv  — predicted time/throughput per (N, batch_size)
#   benchmark_results_analysis.png  — 2-panel: predicted time + predicted throughput
#
# Estimated runtime for default sizes (1..512) on A100: ~60 min
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Default sweep (sizes 1..512, extrapolate to 1k..50k)
#   sbatch emulator/training_data/gpu_job_benchmark.sh
#
#   # Focus on larger sizes only
#   sbatch emulator/training_data/gpu_job_benchmark.sh --sizes 64 128 256 512
#
#   # Custom extrapolation targets
#   sbatch emulator/training_data/gpu_job_benchmark.sh --target-sizes 5000 10000 50000
#
#   # Quick CPU sanity check (tiny k-grid, run locally without sbatch)
#   python3 emulator/training_data/benchmark_batch_size.py --sizes 1 2 4 --num-k 10 --target-sizes 10 100
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=02:00:00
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
$PY emulator/training_data/benchmark_batch_size.py "$@"
