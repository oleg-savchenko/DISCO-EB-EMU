#!/bin/bash
#
# gpu_job_bench.sh — datagen_v2 benchmarks on one A100 (Sol).
# All arguments are forwarded to emulator/datagen_v2/bench.py, e.g.
#   sbatch emulator/datagen_v2/gpu_job_bench.sh profile --batch 32
#   sbatch emulator/datagen_v2/gpu_job_bench.sh jac --batch 32 --variants v7,lu_cls
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=03:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: Python runs in the Ubuntu 22.04 container (~/bin/crun) with the discoeb env.
# No srun: Sol nodes are shared (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false

cd /cfs/home/olsa2593/EB-DISCO-EMU/emulator/datagen_v2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY bench.py "$@"
