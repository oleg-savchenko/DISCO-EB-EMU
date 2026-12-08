#!/bin/bash
#
# gpu_job_notebook.sh — execute a notebook on one A100 in the discoeb env (run_notebook.py,
# no Jupyter needed); outputs are written back into the notebook.
#   sbatch emulator/datagen_v2/upstream/gpu_job_notebook.sh nb_fisher_forecast_emu_upstream.ipynb
#
#SBATCH --job-name=nb_run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=04:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

REPO=/cfs/home/olsa2593/EB-DISCO-EMU
PY="$HOME/bin/crun -e discoeb python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $REPO/emulator/datagen_v2/upstream
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
$PY run_notebook.py "$@"
