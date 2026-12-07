#!/bin/bash
#
# gpu_job_evaluate_sobolev.sh — Evaluate P(k) emulators with Jacobian comparison
#
# Runs emulator/evaluate_sobolev.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# KEY OPTIONS:
#   --models PKL...    One or more .pkl model files to compare  [required]
#   --labels STR...    Display names for each model             [default: filename stems]
#   --data   PATH      Input .npz with dlogPk_dtheta            [default: ./emulator/EH/training_data_eh.npz]
#   --output-dir PATH  Directory for output plots/CSVs          [default: ./emulator/EH/runs/eval_sobolev]
#   --n-eval N         Number of samples to evaluate (0=all)    [default: 0]
#
# EXAMPLE (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   sbatch emulator/EH/gpu_job_evaluate_sobolev.sh \
#       --models emulator/EH/runs/model_eh.pkl \
#                emulator/EH/runs/model_sobolev.pkl \
#       --labels standard sobolev_l1 \
#       --output-dir emulator/EH/runs/eval_sobolev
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

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/evaluate_sobolev.py "$@"
