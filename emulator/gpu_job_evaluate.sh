#!/bin/bash
#
# gpu_job_evaluate.sh — Evaluate and compare trained P(k) emulators
#
# Runs emulator/evaluate.py on a GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS:
#   --data        PATH         Input .npz file                     [default: ./emulator/training_data/training_data_disco_eb_custom_k.npz]
#   --models      PKL [PKL ...]  Trained model pkl files           [required]
#   --labels      LABEL [...]  Display names for each model        [default: filename stems]
#   --n-eval      N            Number of random eval samples       [default: 0 = all]
#   --n-examples  N            Example P(k) curves to plot         [default: 8]
#   --seed        N            Random seed for eval subset         [default: 42]
#   --output-dir  PATH         Directory for output plots          [default: ./emulator/runs]
#
# Outputs saved to --output-dir:
#   eval_examples.png   — example P(k) curves with residuals
#   eval_statistics.png — fractional error bands + R²(k) vs k
#   eval_summary.png    — bar chart of summary metrics
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Compare both trained models
#   sbatch emulator/gpu_job_evaluate.sh \
#       --models ./emulator/runs/model_train.pkl \
#                ./emulator/runs/model_jax_nn.pkl \
#       --labels train.py jax_nn.py
#
#   # Evaluate a single model on all data
#   sbatch emulator/gpu_job_evaluate.sh \
#       --models ./emulator/runs/model_train.pkl \
#       --n-eval 0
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
mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/emulator/runs

cd /cfs/home/olsa2593/EB-DISCO-EMU
$PY emulator/evaluate.py "$@"
