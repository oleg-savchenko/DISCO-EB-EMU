#!/bin/bash
#
# gpu_job_generate.sh — Generate DISCO-EB matter power spectrum training data
#
# Runs emulator/generate_training_data.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS:
#   --num-samples N       Number of cosmologies to generate       [default: 10000]
#   --batch-size  N       Cosmologies per vmap batch              [default: 500]
#   --seed        N       Random seed for LHS sampling            [default: 42]
#   --output      PATH    Output .npz file path                   [default: ./emulator/training_data/training_data_disco_eb_custom_k.npz]
#   --k-min       FLOAT   Minimum k [h/Mpc]                       [default: 1e-5]
#   --k-max       FLOAT   Maximum k [h/Mpc]                       [default: 10.0]
#   --num-k       N       Number of log-spaced k modes            [default: 420]
#   --ob-h2-min/max       Per-parameter LHS bounds (6 cosmological params):
#   --omc-h2-min/max        omega_b h^2, omega_cdm h^2, h, n_s,
#   --h-min/max             ln(10^10 A_s), z
#   --ns-min/max
#   --lnas-min/max
#   --z-min/max
#
# Outputs saved to ./emulator/training_data/:
#   <stem>.npz       — training data (cosmo_params_samples, k_modes, power_spectra)
#   <stem>_lhs.png   — LHS parameter coverage plot
#   <stem>_pks.png   — sample P(k) curves
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Smoke test: 10 samples
#   sbatch emulator/training_data/gpu_job_generate.sh --num-samples 10 --batch-size 10
#
#   # Default full run (10k samples, batch size 500)
#   sbatch emulator/training_data/gpu_job_generate.sh
#
#   # 50k samples with custom output path
#   sbatch emulator/training_data/gpu_job_generate.sh --num-samples 50000 \
#       --output ./emulator/training_data/data_50k.npz
#
#   # Narrow redshift range z in [0, 2]
#   sbatch emulator/training_data/gpu_job_generate.sh --num-samples 10000 \
#       --z-min 0.0 --z-max 2.0 \
#       --output ./emulator/training_data/data_z0_2.npz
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
srun python3 emulator/training_data/generate_training_data.py "$@"
