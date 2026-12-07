#!/bin/bash
#
# gpu_job_evaluate_factorized.sh — Evaluate factorized_v1 and standard emulators
#
# Runs emulator/evaluate_factorized.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# KEY OPTIONS:
#   --models PKL...    One or more .pkl model files to compare  [required]
#   --labels STR...    Display names for each model             [default: filename stems]
#   --data   PATH      Input .npz                               [default: ./emulator/training_data/training_data_disco_eb_custom_k.npz]
#   --output-dir PATH  Directory for output plots/CSVs          [default: ./emulator/runs/eval_factorized]
#   --n-eval N         Number of samples to evaluate (0=all)    [default: 0]
#
# EXAMPLE (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   sbatch emulator/gpu_job_evaluate_factorized.sh \
#       --models emulator/runs/model_factorized.pkl \
#                emulator/runs/model_discoeb_joint.pkl \
#       --labels factorized joint \
#       --output-dir emulator/runs/eval_factorized_vs_joint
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
$PY emulator/evaluate_factorized.py "$@"
