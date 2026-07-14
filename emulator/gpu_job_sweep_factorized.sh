#!/bin/bash
#
# gpu_job_sweep_factorized.sh — Train factorized emulators over the same
# n_train grid as the existing standard/sobolev sweep, then run the merged
# scaling analysis (analyze_sweep_factorized.py).
#
# Skips N values whose factorized_n{N}.pkl already exists, so the job can be
# resubmitted to resume.
#
#   sbatch emulator/gpu_job_sweep_factorized.sh
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export OMP_NUM_THREADS=18

mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/emulator/runs/sweep_n_train

cd /gpfs/home5/osavchenko/EB-DISCO-EMU

for N in 100 500 1000 2000 3000 4000 5000 6000 7000 8000 9000 10000; do
    OUT=./emulator/runs/sweep_n_train/factorized_n${N}.pkl
    if [ -f "$OUT" ]; then
        echo "== skip N=${N} (exists) =="
        continue
    fi
    echo "== training factorized N=${N} =="
    srun python3 emulator/train_factorized.py \
        --n-train "$N" \
        --output "$OUT"
done

echo "== scaling analysis =="
srun python3 emulator/analyze_sweep_factorized.py
