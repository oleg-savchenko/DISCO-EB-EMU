#!/bin/bash
#
# gpu_job_train_factorized.sh — Train the factorized matter P(k) emulator
# (analytic n_s/A_s part + learned 4-parameter residual, see
# emulator/train_factorized.py).
#
# All arguments after the script name are forwarded to the Python script.
# Accepts the same flags as gpu_job_train.sh, plus:
#   --test-data PATH   Independent test .npz for final metrics
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   sbatch emulator/gpu_job_train_factorized.sh \
#       --test-data ./emulator/training_data/training_data_disco_eb_custom_k.npz \
#       --output ./emulator/runs/model_factorized_42.pkl --seed 42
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
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/emulator/runs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/train_factorized.py "$@"
