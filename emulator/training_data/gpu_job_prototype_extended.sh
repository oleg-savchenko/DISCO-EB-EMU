#!/bin/bash
#
# gpu_job_prototype_extended.sh — Validate the fast-Jacobian tricks on the
# extended 9-parameter space (w0, wa, mnu added). Correctness vs FD ground
# truth first, then production-shape timing.
#
#   sbatch emulator/training_data/gpu_job_prototype_extended.sh
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=01:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs

cd /cfs/home/olsa2593/EB-DISCO-EMU

echo "===== phase 1: correctness vs FD (9 params) ====="
$PY emulator/training_data/prototype_extended_params.py \
    --nk 4 --kmin 1e-3 --kmax 1.0 --batch 1 --fd

echo "===== phase 2: production-shape timing (9 params) ====="
$PY emulator/training_data/prototype_extended_params.py \
    --nk 420 --kmin 1e-5 --kmax 10.0 --batch 8 --bench
