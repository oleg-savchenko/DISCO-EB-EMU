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
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/hessian_check.py --count 16 --nk-sub 60 --fd-check "$@"
