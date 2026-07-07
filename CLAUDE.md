# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**DISCO-EB** is a differentiable linear Einstein-Boltzmann (EB) solver implemented in JAX. It is part of the DISCO-DJ framework (DIfferentiable Simulations for COsmology, Done with Jax). The solver computes cosmological perturbations and matter power spectra in a fully autodifferentiable manner.

The long-term goal of this fork is to build and optimise a neural network **emulator** for DISCO-EB that exploits its differentiability. A fast, differentiable emulator enables:
- Rapid P(k) evaluation as a drop-in replacement for the full solver in downstream inference
- Gradient-based cosmological parameter inference (HMC, variational inference) where gradients flow through the emulator
- Fisher matrix forecasts via `jax.jacfwd` through the emulator
- Sobolev (derivative-matching) training, where DISCO-EB's autodiff-computed ∂P(k)/∂θ supervise the emulator's own gradients — making the emulator accurate both in function value and in gradient space

Key DISCO-EB capabilities used by the emulator pipeline:
- Standard LCDM with Quintessence dark energy (w0, wa) and massive neutrinos (one species)
- Batched perturbation solving for throughput on GPU
- `jax.grad` / `jax.jacfwd` through the full solver for derivative training data

## Installation

```bash
source /gpfs/home5/osavchenko/venvs/eb/bin/activate
pip install -e '.[dev]'
# Verify the venv uses the local checkout, not the installed 0.1.0 from site-packages:
python -c "import discoeb; print(discoeb.__file__)"
# Should print .../EB-DISCO-EMU/src/discoeb/__init__.py
```

The venv at `/gpfs/home5/osavchenko/venvs/eb` must be pinned to the local source. `src/discoeb/perturbations.py` has been modified (3-return `evolve_perturbations`); the installed 0.1.0 copy will crash on import.

## Testing

```bash
pytest                          # all tests
pytest tests/test_background.py # single file
pytest --benchmark-enable       # include benchmarks
```

Tests validate against CLASS output and a stored v0.1.0 baseline. Run on GPU.

## HPC execution

```bash
module load 2024
module load Python/3.12.3-GCCcore-13.3.0
```

SLURM job scripts: `gpu_job.sh` (solver), `emulator/gpu_job_train.sh` (training), `emulator/gpu_job_evaluate.sh` (evaluation). All forward CLI arguments to the underlying Python script via `"$@"`.

**Venv vs module load:** The `eb` venv is only needed when running scripts interactively on the login node. All scripts (including ones that import `discoeb`) work without the venv when submitted via `sbatch`, because `module load Python/3.12.3-GCCcore-13.3.0` provides a Python that has `discoeb` registered via its editable install. Running `python3` directly on the login node uses a different Python without `discoeb`.

## Architecture

### Core Physics Pipeline

1. **`background.py`** — Integrates conformal time ODE; returns spline interpolators for H(a), χ(a), xe(a). Entry point: `evolve_background()`.

2. **`thermodynamics_recfast.py`** — JAX port of Recfast 1.5; computes ionisation fraction xe(a). Called from `evolve_background()`.

3. **`perturbations.py`** — Core perturbation solver in synchronous gauge. Entry points:
   - `evolve_perturbations(param, kmodes, aexp_out)` — returns `(y, kmodes, param_bg)` (3-tuple; local modification)
   - `get_power(k, y, idx, param)` — extracts matter P(k) from the ODE output

4. **`cosmo.py`** — Neutrino momentum binning, background neutrino state, angular diameter distance.

### Numerical Infrastructure

- **`spline_interpolation.py`** — Natural cubic spline registered as a JAX PyTree (Thomas algorithm). Passes transparently through JIT/vmap.
- **`ode_integrators_stiff.py`** — Rosenbrock (Rodas5) and GRKT4 integrators on Diffrax. Required because the perturbation equations are stiff; the Jacobian must be updated if equations change.
- **`util.py`** — Gauss-Laguerre quadrature, Lanczos gamma for neutrino integrals.

### Emulator (`emulator/`)

**Training data generation**
- `training_data/generate_training_data.py` — Latin Hypercube Sampling over 6 cosmological parameters, batched DISCO-EB evaluation, saves `.npz`. Default: 10k cosmologies, 420 k-modes in [1e-5, 10] h/Mpc.
- `training_data/benchmark_batch_size.py` — Sweeps vmap batch sizes to find peak GPU throughput before a large generation run.
- Current datasets: `training_data_10k.npz` (training), `training_data_disco_eb_custom_k.npz` (4k independent test set).

**Model architecture (CosmoPower-JAX style)**
- Feed-forward network with learnable activations: f(x, α, β) = (β + σ(αx)(1−β)) · x
- Inputs: 6 cosmological parameters [ω_b, ω_cdm, h, n_s, ln10¹⁰A_s, z], normalised to zero mean / unit variance
- Outputs: log10(P(k)) on a fixed 420-point k-grid, denormalised by feat_mean/feat_std
- Default architecture: 3 × 512 hidden layers; 5-stage LR annealing 1e-2 → 1e-6; patience 100 per stage
- **Must train in log10(P(k)) space** — raw linear P(k) concentrates the loss on large scales and gives O(10%) relative errors at high k; log-space training gives <0.1% at p95

**Scripts**
- `train.py` — Clean, flag-driven training script. `--log-transform` is on by default. Saves `.pkl` containing weights, normalisation stats, k-modes, and `log_transform` flag. The `predict()` function always returns linear P(k), inverting the transform automatically.
- `run_jax_nn.py` — Launcher for `jax_nn.py` (the original-style training function). Both scripts produce the same pkl format and use the same `evaluate.py`.
- `evaluate.py` — Model-agnostic evaluation: loads one or more `.pkl` files, runs inference, plots fractional error bands, 1−R²(k) per k-mode, and a summary bar chart with per-bar value labels.
- `utils.py` — Shared data generation utilities (`compute_matter_power_batched`, `generate_lhs_samples`, `plot_training_curves` with CSV loss history export).

**pkl format versioning**
- 12-element pkl: train.py with `scalar_output_bias` flag
- 11-element pkl: train.py without the flag (older saves)
- 13-element pkl: jax_nn.py format (`log_transform` is not stored; evaluate.py hardcodes `True`)

**Current best model**
`emulator/runs/model_train_log_42.pkl` — train.py, seed 42, log-transform, 3×512. Median fractional error 0.019%, p95 0.088%, max 2.7% (outlier cosmology).

**Reference: old notebooks**
`emulator/old_scripts/` contains earlier Sobolev training experiments from the old repo (`jax_nn_sobolev.py`, `jax_nn_sobolev2.py`, Jupyter notebooks). These explored matching ∂P(k)/∂θ as an auxiliary training signal. They are reference material, not production code.

### Tests (`tests/`)

- `test_background.py` — Validates xe, χ, H against v0.1.0 baseline; tolerance ~1%
- `test_perturbations.py` — Validates P(k) against CLASS output over 512 k-modes in [1e-5, 1e2] Mpc⁻¹

## Key Technical Notes

**JAX version compatibility:** `jnp.trapz` was removed in newer JAX; code uses `jax.scipy.integrate.trapezoid` with a fallback. Watch for similar deprecations.

**Batching pattern:** `evolve_perturbations_batched` uses `jax.vmap` over k-modes. For JIT-compiled runs, pass a fixed-size k-array.

**LHS non-extensibility:** Latin Hypercube designs cannot be extended — generating more samples requires a new seed and concatenating. The 4k and 10k datasets use the same seed 42 but different N, so they have zero overlap and are safe to use as independent train/test sets.

**Editable install:** If tests crash on import, the venv is pointing at the installed `discoeb` 0.1.0. Re-run `pip install -e .` from the repo root.

## Future Development Directions

The central research direction is building a **differentiable emulator** — one whose gradients ∂P(k)/∂θ match those of the full DISCO-EB solver. This requires:

1. **Sobolev training** — augment the standard log10(P(k)) loss with a derivative loss term:
   `L = L_function + λ · L_derivative`
   where L_derivative = RMSE(∂log P/∂θ_emulator − ∂log P/∂θ_DISCO-EB).
   The derivative training data (Jacobians) must be pre-computed using `jax.jacfwd` through DISCO-EB and stored in the `.npz` alongside P(k). See `emulator/old_scripts/jax_nn_sobolev.py` for a prior attempt.

2. **Gradient accuracy benchmarking** — after training, compare `jax.jacfwd(emulator)` vs `jax.jacfwd(DISCO-EB)` across the test set. The relevant quantity is the relative error in ∂log P(k)/∂θ_i for each parameter, not just P(k) accuracy.

3. **HMC / Fisher forecast integration** — once gradient accuracy is validated, plug the emulator into a downstream inference pipeline (e.g. NumPyro or Blackjax HMC) and verify that posteriors match those from the full solver.

4. **Hyperparameter optimisation** — most impactful levers are depth (try 4×512), batch size schedule (smaller early, larger late), and patience. The bottleneck at this point is more likely training set size than architecture; scaling to 50k cosmologies is the clearest path to sub-0.01% accuracy.

5. **Training data scaling** — Sobolev training requires Jacobian computation (6 parameters × 420 k-modes per cosmology), which is 2–5× more expensive per sample than function-only data. Budget accordingly when designing the generation job.
