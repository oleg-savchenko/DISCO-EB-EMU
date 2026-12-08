#!/bin/bash
#
# gpu_job_upstream.sh — benchmark upstream DISCO-EB v2.5 (modax) on one A100 (Sol).
# Runs in the Ubuntu 24.04 container (sol/crun24) with the env /cfs/data/olsa2593/envs/discoeb2
# (built from the upstream uv.lock with Python 3.10 / CUDA 12). Arguments go to bench_upstream.py:
#   sbatch emulator/datagen_v2/upstream/gpu_job_upstream.sh speed --config matched --batch 128,512 --jac
#   sbatch emulator/datagen_v2/upstream/gpu_job_upstream.sh accuracy --config matched --n 32 --jac
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=02:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

REPO=/cfs/home/olsa2593/EB-DISCO-EMU
PY="$REPO/sol/crun24 -e discoeb2 python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NUMBA_CACHE_DIR=/cfs/data/olsa2593/.cache/numba
# modax builds its XLA<->Numba C++ bridge into $TMPDIR at first use; the 24.04 rootfs has no
# g++, so it was prebuilt there with the 22.04 container's g++ (see datagen_v2/upstream/README).
export TMPDIR=/cfs/data/olsa2593/.cache/modax_tmp
mkdir -p $NUMBA_CACHE_DIR

cd $REPO/emulator/datagen_v2/upstream
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
$PY bench_upstream.py "$@"
