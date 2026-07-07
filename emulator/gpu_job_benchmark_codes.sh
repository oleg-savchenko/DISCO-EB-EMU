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
srun python3 emulator/benchmark_codes.py "$@"
