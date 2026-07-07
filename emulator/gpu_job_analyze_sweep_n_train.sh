#!/bin/bash
#
# gpu_job_analyze_sweep_n_train.sh — Evaluate all sweep models and produce scaling plots
#
# Runs emulator/analyze_sweep_n_train.py on a GPU node.
# All arguments are forwarded to the Python script.
#
# KEY OPTIONS (all have defaults, see analyze_sweep_n_train.py --help):
#   --sweep-dir PATH     Directory with standard_n*.pkl / sobolev_n*.pkl
#   --data      PATH     Test .npz (must contain dlogPk_dtheta)
#   --output-dir PATH    Where to write CSV and PNGs
#
# EXAMPLE (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   sbatch emulator/gpu_job_analyze_sweep_n_train.sh \
#       --output-dir emulator/runs/scaling_analysis
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/analyze_sweep_n_train.py "$@"
