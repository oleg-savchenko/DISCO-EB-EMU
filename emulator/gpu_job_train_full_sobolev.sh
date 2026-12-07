#!/bin/bash
#
# gpu_job_train_full_sobolev.sh — Train a combined θ-Jacobian + k-derivative
# Sobolev P(k) emulator
#
# Runs emulator/train_full_sobolev.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# Combines BOTH derivative-matching terms that exist separately elsewhere in
# this repo:
#   - θ-Jacobian term (emulator/train_sobolev.py): ∂log10P/∂θ_cosmo via
#     jax.jacfwd — the expensive part (~6x/step overhead, unchanged).
#   - k-derivative term (emulator/train_k_sobolev.py): d(log10P)/d(log10k)
#     via a fixed finite-difference matrix — negligible extra cost, reuses
#     the same forward-pass predictions already computed for L_fn.
#
# Setting either lambda to 0.0 disables that term (functionally, not
# byte-identical to running the single-term script).
#
# KEY OPTIONS:
#   --sobolev-lambda FLOAT  Weight λ_θ for the θ-Jacobian loss term  [default: 1.0]
#   --jac-norm       {none,feat_std,rms_column,rms_kcolumn}         [default: none]
#   --k-deriv-lambda FLOAT  Weight λ_k for the k-derivative loss term [default: 1.0]
#   --k-deriv-order  {2,4}  Finite-difference order for d/d(log10 k)  [default: 2]
#   --data           PATH   Input .npz with dlogPk_dtheta      [default: ./emulator/training_data/training_data_10k.npz]
#   --output         PATH   Output .pkl path        [default: ./emulator/runs/model_full_sobolev.pkl]
#   --n-hidden       N...   Hidden layer widths      [default: 512 512 512]
#   --learning-rates LR...  Per-stage LR schedule    [default: 1e-2 1e-3 1e-4 1e-5 1e-6]
#   --batch-sizes    B...   Per-stage batch sizes    [default: 1024×5]
#   --max-epochs     E...   Per-stage epoch caps     [default: 1000×5]
#   --patience       P...   Per-stage early-stop patience [default: 100×5]
#   --seed           N      RNG seed                 [default: 5]
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Combine train_sobolev.py's default θ-lambda with the known-good k-lambda=0.3
#   sbatch emulator/gpu_job_train_full_sobolev.sh \
#       --sobolev-lambda 1.0 --k-deriv-lambda 0.3 \
#       --output emulator/runs/model_full_sobolev.pkl
#
#   # Compare against the two single-term models:
#   sbatch emulator/gpu_job_evaluate_sobolev.sh \
#       --models emulator/runs/model_sobolev_discoeb_joint.pkl \
#                emulator/runs/model_k_sobolev_l0.3.pkl \
#                emulator/runs/model_full_sobolev.pkl \
#       --labels theta_only k_only full_sobolev \
#       --output-dir emulator/runs/eval_full_sobolev
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=00:35:00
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
$PY emulator/train_full_sobolev.py "$@"
