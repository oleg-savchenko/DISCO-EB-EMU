#!/bin/bash
#
# gpu_job_gen_upstream.sh — run a script of datagen_v2/upstream (default gen_upstream.py) on one
# A100 in the Ubuntu 24.04 container with the upstream env. First argument: the script.
#   sbatch emulator/datagen_v2/upstream/gpu_job_gen_upstream.sh gen_upstream.py --num-samples 4096 --seed 2 --jac --output ...
#
#SBATCH --job-name=gen_up
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=06:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

REPO=/cfs/home/olsa2593/EB-DISCO-EMU
PY="$REPO/sol/crun24 -e discoeb2 python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NUMBA_CACHE_DIR=/cfs/data/olsa2593/.cache/numba
export TMPDIR=/cfs/data/olsa2593/.cache/modax_tmp
mkdir -p $NUMBA_CACHE_DIR
cd $REPO/emulator/datagen_v2/upstream
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
SCRIPT=${1:-gen_upstream.py}; shift
$PY "$SCRIPT" "$@" 2>&1 | grep --line-buffered -v Warning
