#!/bin/bash
#
# gpu_job_train_jax_nn.sh — Train jax_nn.py emulator on DISCO-EB training data
#
# Runs emulator/run_jax_nn.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# OPTIONS (same interface as gpu_job_train.sh for direct comparison):
#   --data    PATH          Input .npz file                              [default: ./emulator/training_data/training_data_10k.npz]
#   --output  PATH          Output model .pkl (extension added auto)     [default: ./emulator/runs/model_jax_nn]
#   --n-hidden N [N ...]    Hidden layer widths                          [default: 512 512 512]
#   --learning-rates LR [LR ...]                                         [default: 1e-2 1e-3 1e-4 1e-5 1e-6]
#   --batch-sizes    B  [B  ...]                                         [default: 1024 1024 1024 1024 1024]
#   --max-epochs     E  [E  ...]                                         [default: 1000 1000 1000 1000 1000]
#   --patience       P  [P  ...]                                         [default: 100 100 100 100 100]
#   --val-split      FLOAT                                               [default: 0.1]
#   --seed           N                                                   [default: 5]
#
# EXAMPLES (run from /gpfs/home5/osavchenko/EB-DISCO-EMU):
#
#   # Default run — identical hyperparams to gpu_job_train.sh for fair comparison
#   sbatch emulator/gpu_job_train_jax_nn.sh
#
#   # Custom output path
#   sbatch emulator/gpu_job_train_jax_nn.sh --output ./emulator/runs/model_jax_nn_run2
#
#   # Quick CPU smoke test (run locally without sbatch)
#   python3 emulator/run_jax_nn.py \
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
srun python3 emulator/run_jax_nn.py "$@"
