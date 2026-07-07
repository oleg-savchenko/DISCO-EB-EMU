#!/bin/bash
#
# gpu_job_evaluate_sobolev.sh — Evaluate P(k) emulators with Jacobian comparison
#
# Runs emulator/evaluate_sobolev.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# KEY OPTIONS:
#   --models PKL...    One or more .pkl model files to compare  [required]
#   --labels STR...    Display names for each model             [default: filename stems]
#   --data   PATH      Input .npz with dlogPk_dtheta            [default: ./emulator/EH/training_data_eh.npz]
#   --output-dir PATH  Directory for output plots/CSVs          [default: ./emulator/EH/runs/eval_sobolev]
#   --n-eval N         Number of samples to evaluate (0=all)    [default: 0]
#
# EXAMPLE (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   sbatch emulator/EH/gpu_job_evaluate_sobolev.sh \
#       --models emulator/EH/runs/model_eh.pkl \
#                emulator/EH/runs/model_sobolev.pkl \
#       --labels standard sobolev_l1 \
#       --output-dir emulator/EH/runs/eval_sobolev
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=00:10:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/evaluate_sobolev.py "$@"
