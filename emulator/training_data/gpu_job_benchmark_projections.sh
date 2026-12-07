#!/bin/bash
#
# gpu_job_benchmark_projections.sh — Time full Jacobians/Hessians of
# log10 P(k) through DISCO-EB against their random projections (J·v, H·v,
# v1ᵀHv2 via jvp). Compile run and warmed-up runs reported separately.
# See emulator/training_data/benchmark_derivative_projections.py.
#
#   sbatch emulator/training_data/gpu_job_benchmark_projections.sh
#   sbatch emulator/training_data/gpu_job_benchmark_projections.sh --nk-sub 420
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
$PY emulator/training_data/benchmark_derivative_projections.py "$@"
