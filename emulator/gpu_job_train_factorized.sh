#!/bin/bash
#
# gpu_job_train_factorized.sh — Train the factorized matter P(k) emulator
# (analytic n_s/A_s part + learned 4-parameter residual, see
# emulator/train_factorized.py).
#
# All arguments after the script name are forwarded to the Python script.
# Accepts the same flags as gpu_job_train.sh, plus:
#   --test-data PATH   Independent test .npz for final metrics
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   sbatch emulator/gpu_job_train_factorized.sh \
#       --test-data ./emulator/training_data/training_data_disco_eb_custom_k.npz \
#       --output ./emulator/runs/model_factorized_42.pkl --seed 42
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=00:10:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs
mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/emulator/runs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/train_factorized.py "$@"
