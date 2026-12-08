#!/bin/bash
#
# gpu_job_batch_sweep.sh — batch-size sweep of the upstream generator path (one process per
# point), then the plots (results/batch_sweep.png) in the discoeb env.
#   sbatch emulator/datagen_v2/upstream/gpu_job_batch_sweep.sh
#
#SBATCH --job-name=batch_sweep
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
PY="$REPO/sol/crun24 -e discoeb2 python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NUMBA_CACHE_DIR=/cfs/data/olsa2593/.cache/numba
export TMPDIR=/cfs/data/olsa2593/.cache/modax_tmp
cd $REPO/emulator/datagen_v2/upstream
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
CSV=results/batch_sweep.csv
for B in 16 32 64 128 256 512 1024 2048; do
  $PY bench_batch_upstream.py --mode spec --batch $B --csv $CSV 2>&1 | grep --line-buffered -v Warning
done
for B in 32 64 128 256 512 1024; do
  $PY bench_batch_upstream.py --mode jac --batch $B --csv $CSV 2>&1 | grep --line-buffered -v Warning
done
$HOME/bin/crun -e discoeb python plot_batch_sweep.py --csv $CSV 2>&1 | grep --line-buffered -v Warning
