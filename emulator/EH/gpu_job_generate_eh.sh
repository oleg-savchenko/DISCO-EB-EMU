#!/bin/bash
#
# gpu_job_generate_eh.sh — Generate EH training data with Jacobians
#
# Runs emulator/EH/generate_eh_data.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS:
#   --num-samples N       Number of cosmologies to generate       [default: 10000]
#   --batch-size  N       Cosmologies per vmap batch              [default: 500]
#   --seed        N       Random seed for LHS sampling            [default: 42]
#   --output      PATH    Output .npz file path                   [default: ./emulator/EH/training_data_eh.npz]
#   --k-min       FLOAT   Minimum k [h/Mpc]                       [default: 1e-5]
#   --k-max       FLOAT   Maximum k [h/Mpc]                       [default: 10.0]
#   --num-k       N       Number of log-spaced k modes            [default: 420]
#   --ob-h2-min/max       Per-parameter LHS bounds (6 params):
#   --omc-h2-min/max        omega_b h^2, omega_cdm h^2, h, n_s, sigma8, z
#   --h-min/max
#   --ns-min/max
#   --sigma8-min/max
#   --z-min/max
#
# Outputs saved alongside the .npz:
#   <stem>_lhs.png    — LHS parameter coverage plot
#   <stem>_pks.png    — 100 sample P(k) curves
#   <stem>_derivs.png — ∂log₁₀P(k)/∂θ panels (2×3 grid)
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Smoke test: 50 samples
#   sbatch emulator/EH/gpu_job_generate_eh.sh --num-samples 50 --batch-size 50
#
#   # Default full run (10k samples)
#   sbatch emulator/EH/gpu_job_generate_eh.sh
#
#   # Custom output path
#   sbatch emulator/EH/gpu_job_generate_eh.sh \
#       --num-samples 5000 --output ./emulator/EH/training_data_eh_5k.npz
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=00:20:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs
mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/emulator/EH

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/EH/generate_eh_data.py "$@"
