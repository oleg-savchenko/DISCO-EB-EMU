#!/bin/bash
#
# gpu_job_train_pca.sh — train a PCA-output emulator (emulator/pca/train_pca.py) on one A100.
#   sbatch emulator/pca/gpu_job_train_pca.sh --data D.npz --n-train 10000 --mode sobolev --n-pca 96 --seed 5 --output emulator/runs/pca/x.pkl
#
#SBATCH --job-name=train_pca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=02:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err
PY="$HOME/bin/crun -e discoeb python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/pca/train_pca.py "$@"
