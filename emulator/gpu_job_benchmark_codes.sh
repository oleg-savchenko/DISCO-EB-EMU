#!/bin/bash
#
# gpu_job_benchmark_codes.sh — Time CLASS, DISCO-EB, and emulator on one cosmology.
#
# All arguments are forwarded to benchmark_codes.py.
#
# OPTIONS (see benchmark_codes.py --help):
#   --model   PATH   Emulator pkl         [default: emulator/runs/model_discoeb.pkl]
#   --output  PATH   CSV output path      [default: none]
#   --no-class       Skip CLASS runs
#   --no-high        Skip high-precision runs
#
# EXAMPLE:
#   sbatch emulator/gpu_job_benchmark_codes.sh \
#       --model emulator/runs/model_discoeb.pkl \
#       --output emulator/runs/benchmark_codes.csv
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=01:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/benchmark_codes.py "$@"
