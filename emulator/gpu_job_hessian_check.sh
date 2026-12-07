#!/bin/bash
#
# gpu_job_hessian_check.sh — De-risking test for Sobolev-2 (Hessian) training:
# ground-truth d2log10P/dtheta2 through DISCO-EB (nested jacfwd) vs the
# Hessians implied by existing emulators. See emulator/hessian_check.py.
#
# The truth computation checkpoints per cosmology and auto-resumes, so the
# job can be resubmitted if it times out.
#
#   sbatch emulator/gpu_job_hessian_check.sh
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

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/hessian_check.py --count 16 --nk-sub 60 --fd-check "$@"
