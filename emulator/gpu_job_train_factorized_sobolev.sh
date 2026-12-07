#!/bin/bash
#
# gpu_job_train_factorized_sobolev.sh — Sobolev training for the factorized
# P(k) emulator (analytic n_s/A_s [+ optional EH shape/growth] reference,
# derivative-matching loss on the residual).
#
# Runs emulator/train_factorized_sobolev.py on a single A100 GPU node.
# All arguments after the script name are forwarded to the Python script.
#
# KEY OPTIONS:
#   --reference      {primordial,eh,eh_no_growth}  Analytic reference [default: eh]
#   --sobolev-lambda FLOAT  Weight λ for derivative loss term  [default: 1.0]
#   --jac-norm       {none,feat_std,rms_column,rms_kcolumn}   [default: none]
#   --data           PATH   Input .npz with dlogPk_dtheta      [default: ./emulator/training_data/training_data_10k.npz]
#   --test-data      PATH   Optional independent test .npz
#   --output         PATH   Output .pkl path        [default: ./emulator/runs/model_factorized_sobolev.pkl]
#   --n-hidden       N...   Hidden layer widths      [default: 512 512 512]
#   --learning-rates LR...  Per-stage LR schedule    [default: 1e-2 1e-3 1e-4 1e-5 1e-6]
#   --batch-sizes    B...   Per-stage batch sizes    [default: 1024×5]
#   --max-epochs     E...   Per-stage epoch caps     [default: 1000×5]
#   --patience       P...   Per-stage early-stop patience [default: 100×5]
#   --seed           N      RNG seed                 [default: 5]
#
# WHY --reference eh IS THE RECOMMENDED DEFAULT HERE (see
# text_files/eh_reference_comparison.md): under VALUE-ONLY training
# (train_factorized.py), 'eh' improves P(k) and omega_b/omega_cdm/h Jacobians
# but makes the z-Jacobian ~3-7x WORSE — jax_cosmo's growth analytically
# explains ~99% of z's true gradient (0% shape benefit, since growth is
# scale-independent), starving the learned residual's z-signal below the
# network's ordinary fitting-noise floor. Dropping growth ('eh_no_growth')
# does NOT cleanly fix this — its large variance-reduction benefit is lost
# too, making almost everything net worse. This script's explicit Sobolev
# term supervises the RESIDUAL Jacobian directly (not raw dlogPk_dtheta — see
# the module docstring for why that would be the wrong target), forcing the
# network to resolve the tiny leftover z-signal while keeping 'eh's
# well-conditioned, big-variance-reduction target — the intended fix.
#
# NOTE: Sobolev training computes vmap(jacfwd(forward)) inside the backward
# pass — several times more expensive per step than value-only training.
# Reduce --batch-sizes if GPU memory is insufficient.
#
# EXAMPLES (run from /cfs/home/olsa2593/EB-DISCO-EMU):
#
#   # Recommended: eh reference + Sobolev (fixes the z-Jacobian regression)
#   sbatch emulator/gpu_job_train_factorized_sobolev.sh \
#       --test-data emulator/training_data/training_data_disco_eb_custom_k.npz \
#       --output emulator/runs/model_factorized_sobolev_eh.pkl
#
#   # Compare evaluation against the value-only factorized models:
#   sbatch emulator/gpu_job_evaluate_factorized.sh \
#       --models emulator/runs/model_factorized.pkl \
#                emulator/runs/model_factorized_eh.pkl \
#                emulator/runs/model_factorized_sobolev_eh.pkl \
#       --labels factorized_primordial factorized_eh factorized_sobolev_eh \
#       --output-dir emulator/runs/eval_factorized_sobolev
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
$PY emulator/train_factorized_sobolev.py "$@"
