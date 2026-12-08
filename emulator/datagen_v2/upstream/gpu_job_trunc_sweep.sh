#!/bin/bash
#
# gpu_job_trunc_sweep.sh — upstream DISCO-EB (matched fp64, RSA off) at several hierarchy
# truncations: spectra speed at B=256 (own z) and P(k) on the first 8 test cosmologies (for
# compare_codes.py against CLASS). Also runs the CLASS precise reference with Recfast on the CPU.
#   sbatch emulator/datagen_v2/upstream/gpu_job_trunc_sweep.sh
#
#SBATCH --job-name=up_trunc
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
mkdir -p $NUMBA_CACHE_DIR
cd $REPO/emulator/datagen_v2/upstream
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

# CLASS precise reference with Recfast (CPU, background while the GPU sweep runs)
$HOME/bin/crun -e jaxemu python class_ref.py --n 8 --precise --recfast 2>&1 | grep -v Warning &
CLASS_PID=$!

CONFIGS=("11 3" "15 3" "20 3" "30 3" "11 5" "30 5")
for cfg in "${CONFIGS[@]}"; do
  set -- $cfg
  echo "=== lmax=$1 nq=$2"
  $PY bench_upstream.py speed --config matched --batch 256 --lmax $1 --nq $2 2>&1 | grep -v Warning
  $PY bench_upstream.py accuracy --config matched --n 8 --lmax $1 --nq $2 2>&1 | grep -v Warning | head -1
done
wait $CLASS_PID
