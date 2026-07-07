#!/bin/bash
#
# gpu_job_evaluate.sh — Evaluate and compare trained P(k) emulators
#
# Runs emulator/evaluate.py on a GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS:
#   --data        PATH         Input .npz file                     [default: ./emulator/training_data/training_data_disco_eb_custom_k.npz]
#   --models      PKL [PKL ...]  Trained model pkl files           [required]
#   --labels      LABEL [...]  Display names for each model        [default: filename stems]
#   --n-eval      N            Number of random eval samples       [default: 0 = all]
#   --n-examples  N            Example P(k) curves to plot         [default: 8]
#   --seed        N            Random seed for eval subset         [default: 42]
#   --output-dir  PATH         Directory for output plots          [default: ./emulator/runs]
#
# Outputs saved to --output-dir:
#   eval_examples.png   — example P(k) curves with residuals
#   eval_statistics.png — fractional error bands + R²(k) vs k
#   eval_summary.png    — bar chart of summary metrics
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Compare both trained models
#   sbatch emulator/gpu_job_evaluate.sh \
#       --models ./emulator/runs/model_train.pkl \
#                ./emulator/runs/model_jax_nn.pkl \
#       --labels train.py jax_nn.py
#
#   # Evaluate a single model on all data
#   sbatch emulator/gpu_job_evaluate.sh \
#       --models ./emulator/runs/model_train.pkl \
#       --n-eval 0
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
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/emulator/runs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/evaluate.py "$@"
