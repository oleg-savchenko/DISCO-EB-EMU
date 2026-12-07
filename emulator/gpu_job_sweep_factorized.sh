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
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=03:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/R-%x.%j.err

# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"

export OMP_NUM_THREADS=8

mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/job_outputs
mkdir -p /cfs/home/olsa2593/EB-DISCO-EMU/emulator/runs/sweep_n_train

cd /cfs/home/olsa2593/EB-DISCO-EMU

for N in 100 500 1000 2000 3000 4000 5000 6000 7000 8000 9000 10000; do
    OUT=./emulator/runs/sweep_n_train/factorized_n${N}.pkl
    if [ -f "$OUT" ]; then
        echo "== skip N=${N} (exists) =="
        continue
    fi
    echo "== training factorized N=${N} =="
    $PY emulator/train_factorized.py \
        --n-train "$N" \
        --output "$OUT"
done

echo "== scaling analysis =="
$PY emulator/analyze_sweep_factorized.py
