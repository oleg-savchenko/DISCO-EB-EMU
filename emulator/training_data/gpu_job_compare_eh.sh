#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#SBATCH --error=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/R-%x.%j.err
module load 2024
module load Python/3.12.3-GCCcore-13.3.0
export OMP_NUM_THREADS=18
mkdir -p /gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs
cd /gpfs/home5/osavchenko/EB-DISCO-EMU
srun python3 emulator/training_data/compare_eh_discoeb.py "$@"
