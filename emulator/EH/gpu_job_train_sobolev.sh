#!/bin/bash
#
# gpu_job_train_sobolev.sh — Train a Sobolev P(k) emulator on EH data
#
# Runs emulator/train_sobolev.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# KEY OPTIONS:
#   --sobolev-lambda FLOAT  Weight λ for derivative loss term  [default: 1.0]
#   --data           PATH   Input .npz with dlogPk_dtheta      [default: ./emulator/EH/training_data_eh.npz]
#   --output         PATH   Output .pkl path                    [default: ./emulator/EH/runs/model_sobolev.pkl]
#   --n-hidden       N...   Hidden layer widths                 [default: 512 512 512]
#   --learning-rates LR...  Per-stage LR schedule               [default: 1e-2 1e-3 1e-4 1e-5 1e-6]
#   --batch-sizes    B...   Per-stage batch sizes               [default: 1024×5]
#   --max-epochs     E...   Per-stage epoch caps                [default: 1000×5]
#   --patience       P...   Per-stage early-stop patience       [default: 100×5]
#   --seed           N      RNG seed                            [default: 5]
#
# NOTE: Sobolev training computes vmap(jacfwd(forward)) inside the backward pass,
# making each step ~6× more expensive than standard training.
# Reduce --batch-sizes if GPU memory is insufficient.
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Default run: λ=1.0, 3×512, standard schedule
#   sbatch emulator/EH/gpu_job_train_sobolev.sh
#
#   # Custom λ
#   sbatch emulator/EH/gpu_job_train_sobolev.sh \
#       --sobolev-lambda 0.1 \
#       --output ./emulator/EH/runs/model_sobolev_l0.1.pkl
#
#   # Compare multiple λ values
#   for lam in 0.01 0.1 1.0 10.0; do
#     sbatch emulator/EH/gpu_job_train_sobolev.sh \
#         --sobolev-lambda $lam \
#         --output ./emulator/EH/runs/model_sobolev_l${lam}.pkl
#   done
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=00:30:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs
mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/emulator/EH/runs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/train_sobolev.py "$@"
