#!/bin/bash
#
# gpu_job_generate.sh — run one of the datagen_v2 generators on one A100 (Sol).
# First argument: the script; the rest are forwarded to it.
#
#   # vanilla training set (spectra only), 10k LHS cosmologies, ~1.5 h on an A100-40GB
#   sbatch emulator/datagen_v2/gpu_job_generate.sh generate_spectra.py \
#       --num-samples 10000 --output ../training_data/spectra_v2_10k.npz
#
#   # Sobolev training set on the SAME cosmologies (P(k) + all 6 Jacobian columns), ~2.2 h
#   sbatch emulator/datagen_v2/gpu_job_generate.sh generate_spectra_jacobians.py \
#       --params-from ../training_data/spectra_v2_10k.npz --output ../training_data/spectra_jac_v2_10k.npz
#
#   # split a run over several GPUs (wall time / n, same GPU time): --start / --count slices
#
# Output paths are relative to emulator/datagen_v2/. Re-submitting the same command resumes
# from the last completed pool.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=08:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: Python runs in the Ubuntu 22.04 container (~/bin/crun) with the discoeb env.
# No srun: Sol nodes are shared (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false

cd /cfs/home/olsa2593/EB-DISCO-EMU/emulator/datagen_v2
SCRIPT=$1; shift
$PY "$SCRIPT" "$@"
