#!/bin/bash
#
# gpu_job_train_k_sobolev.sh — Train a k-axis Sobolev P(k) emulator
#
# Runs emulator/train_k_sobolev.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# This variant supervises d(log10 P)/d(log10 k) — the local spectral slope
# along the fixed k-grid — instead of derivatives w.r.t. cosmological
# parameters (that's emulator/train_sobolev.py). The k-derivative is a fixed
# linear finite-difference operator applied to the network's own output (a
# plain matmul, no jacfwd), so this script needs NO Jacobian training data —
# it runs on any .npz with cosmo_params_samples/power_spectra/k_modes.
#
# KEY OPTIONS:
#   --k-deriv-lambda FLOAT  Weight λ for the k-derivative loss term [default: 1.0]
#   --k-deriv-order  {2,4}  Finite-difference order for d/d(log10 k) [default: 2]
#   --data           PATH   Input .npz (no Jacobians required)     [default: ./emulator/training_data/training_data_10k.npz]
#   --output         PATH   Output .pkl path                        [default: ./emulator/runs/model_k_sobolev.pkl]
#   --n-hidden       N...   Hidden layer widths                     [default: 512 512 512]
#   --learning-rates LR...  Per-stage LR schedule                   [default: 1e-2 1e-3 1e-4 1e-5 1e-6]
#   --batch-sizes    B...   Per-stage batch sizes                   [default: 1024×5]
#   --max-epochs     E...   Per-stage epoch caps                    [default: 1000×5]
#   --patience       P...   Per-stage early-stop patience           [default: 100×5]
#   --seed           N      RNG seed                                [default: 5]
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Default run: λ=1.0, 3×512
#   sbatch emulator/gpu_job_train_k_sobolev.sh \
#       --output emulator/runs/model_k_sobolev.pkl
#
#   # Value-only control (λ=0) for comparison
#   sbatch emulator/gpu_job_train_k_sobolev.sh \
#       --k-deriv-lambda 0.0 \
#       --output emulator/runs/model_k_sobolev_l0.pkl
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/emulator/runs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/train_k_sobolev.py "$@"
