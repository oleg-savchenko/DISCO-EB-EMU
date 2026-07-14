#!/bin/bash
#
# gpu_job_evaluate_factorized.sh — Evaluate factorized_v1 and standard emulators
#
# Runs emulator/evaluate_factorized.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# KEY OPTIONS:
#   --models PKL...    One or more .pkl model files to compare  [required]
#   --labels STR...    Display names for each model             [default: filename stems]
#   --data   PATH      Input .npz                               [default: ./emulator/training_data/training_data_disco_eb_custom_k.npz]
#   --output-dir PATH  Directory for output plots/CSVs          [default: ./emulator/runs/eval_factorized]
#   --n-eval N         Number of samples to evaluate (0=all)    [default: 0]
#
# EXAMPLE (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   sbatch emulator/gpu_job_evaluate_factorized.sh \
#       --models emulator/runs/model_factorized.pkl \
#                emulator/runs/model_discoeb_joint.pkl \
#       --labels factorized joint \
#       --output-dir emulator/runs/eval_factorized_vs_joint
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
srun python3 emulator/evaluate_factorized.py "$@"
