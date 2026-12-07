#!/bin/bash
#
# gpu_job_analyze_sweep_n_train.sh — Evaluate all sweep models and produce scaling plots
#
# Runs emulator/analyze_sweep_n_train.py on a GPU node.
# All arguments are forwarded to the Python script.
#
# KEY OPTIONS (all have defaults, see analyze_sweep_n_train.py --help):
#   --sweep-dir PATH     Directory with standard_n*.pkl / sobolev_n*.pkl
#   --data      PATH     Test .npz (must contain dlogPk_dtheta)
#   --output-dir PATH    Where to write CSV and PNGs
#
# EXAMPLE (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   sbatch emulator/gpu_job_analyze_sweep_n_train.sh \
#       --output-dir emulator/runs/scaling_analysis
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=00:30:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/analyze_sweep_n_train.py "$@"
