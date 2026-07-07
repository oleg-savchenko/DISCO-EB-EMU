#!/bin/bash
#
# gpu_job_train.sh — Train a matter P(k) emulator on DISCO-EB training data
#
# Runs emulator/train.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS (passed after script name to sbatch):
#
#   I/O:
#   --data    PATH          Input .npz file (from gpu_job_generate.sh)  [default: ./emulator/training_data/training_data_10k.npz]
#   --output  PATH          Output model .pkl file                       [default: ./emulator/runs/model.pkl]
#
#   Architecture:
#   --n-hidden N [N ...]    Hidden layer widths                          [default: 512 512 512]
#
#   Per-stage training schedule (all lists must have equal length):
#   --learning-rates LR [LR ...]   Adam LR per stage                    [default: 1e-2 1e-3 1e-4 1e-5 1e-6]
#   --batch-sizes    B  [B  ...]   Mini-batch size per stage             [default: 1024 1024 1024 1024 1024]
#   --max-epochs     E  [E  ...]   Max epochs per stage                  [default: 1000 1000 1000 1000 1000]
#   --patience       P  [P  ...]   Early-stop patience per stage         [default: 100 100 100 100 100]
#   --val-split      FLOAT         Fraction held out for validation      [default: 0.1]
#   --seed           N             JAX PRNG seed                         [default: 5]
#
#   Experimental flags (defaults reproduce emulator/jax_nn.py behaviour):
#   --loss            rmse|mse     Loss function                         [default: rmse]
#   --log-transform               Train on log10(Pk); predict() returns linear Pk
#   --weight-init-scale  FLOAT    Std of N(0,S) weight init             [default: 1e-3]
#   --alpha-init-scale   FLOAT    Std of N(0,S) activation alpha init   [default: 1e-3]
#   --beta-init      normal|uniform  Activation beta init               [default: normal]
#   --joint-optimizer             One optimizer over (weights, h_params) [default: two separate]
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Default training run (3×512 network, 5-stage LR annealing)
#   sbatch emulator/gpu_job_train.sh
#
#   # Custom data file and output
#   sbatch emulator/gpu_job_train.sh \
#       --data ./emulator/training_data/data_50k.npz \
#       --output ./emulator/runs/model_50k.pkl
#
#   # Smaller/faster network for quick experiments
#   sbatch emulator/gpu_job_train.sh \
#       --n-hidden 256 256 256 \
#       --max-epochs 500 500 500 500 500 \
#       --output ./emulator/runs/model_small.pkl
#
#   # Experiment: reproduce train_cpj.py settings to verify the bug
#   sbatch emulator/gpu_job_train.sh \
#       --loss mse --log-transform \
#       --weight-init-scale 0.1 --alpha-init-scale 0.1 \
#       --beta-init uniform --joint-optimizer \
#       --learning-rates 1e-3 --batch-sizes 256 \
#       --max-epochs 1000 --patience 50 \
#       --output ./emulator/runs/model_cpj_settings.pkl
#
#   # Quick CPU smoke test (run locally without sbatch)
#   python3 emulator/train.py \
#       --n-hidden 64 64 \
#       --max-epochs 5 5 --batch-sizes 32 32 --patience 5 5 \
#       --learning-rates 1e-2 1e-3
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=00:10:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/emulator/runs

cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/train.py "$@"
