# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**DISCO-EB** is a differentiable linear Einstein-Boltzmann (EB) solver implemented in JAX. It is part of the DISCO-DJ framework (DIfferentiable Simulations for COsmology, Done with Jax). The solver computes cosmological perturbations and matter power spectra in a fully autodifferentiable manner.

This fork builds a neural-network **emulator** for DISCO-EB that uses the solver's differentiability. The emulator is trained with **Sobolev (derivative-matching) training**: Jacobians ∂log P(k)/∂θ computed with autodiff through DISCO-EB supervise the emulator's own gradients. As a result, the emulator is accurate in both P(k) and ∂P/∂θ.

The emulator is meant for:
- fast P(k) as a drop-in replacement for the solver;
- gradient-based inference (HMC, VI);
- Fisher forecasts via `jax.jacfwd` through the emulator.

**History.** See `emulator/CHRONOLOGY.md` for the dated history of all experiments (Jun–Jul 2026) and the best-model progression. Detailed research notes live in `text_files/` (gitignored, local only).

## Environment (Sol cluster, fysik.su.se)

The repo moved from Snellius to Sol in Dec 2026. Sol's host OS is CentOS 7 (glibc 2.17), which is too old for JAX. **All Python must run inside the Ubuntu 22.04 Singularity container via `~/bin/crun`.** The login node's `python3` is 3.6 and cannot be used.

- **Env:** `/cfs/data/olsa2593/envs/discoeb` (uv venv), built by `sol/setup_env_sol.sh`.
  - JAX 0.9.0.1 + CUDA 12, diffrax 0.7.0, equinox, optax 0.2.8, numpy 2.2.4, scipy 1.13.1, jax_cosmo 0.1.0, pytest.
  - These are pinned to the `jaxemu` env via `sol/constraints_jaxemu.txt`, so uv hardlinks the files from its cache and the env costs almost no extra disk.
  - `setuptools<81` is pinned on purpose: jax_cosmo 0.1.0 imports `pkg_resources`.
  - This repo is installed **editable**, so `import discoeb` resolves to `./src/discoeb`.
- **Running:**
  ```bash
  ~/bin/crun -e discoeb python emulator/train.py --help    # login node (CPU only)
  ~/bin/crun -e discoeb python -c "import discoeb; print(discoeb.__file__)"   # → .../EB-DISCO-EMU/src/discoeb/__init__.py
  ```
  On the login node JAX prints a CUDA `cuInit` error and falls back to CPU. That is expected; CPU is fine for evaluation and small checks.
- **Rebuilding:** `rm -rf /cfs/data/olsa2593/envs/discoeb && bash sol/setup_env_sol.sh`
- **Data:** the large `.npz` files in `emulator/training_data/` are symlinks into `/cfs/data/olsa2593/EB-DISCO-EMU/emulator/training_data/`. `*.npz`, `*.pkl`, `runs/`, `job_outputs/` and `text_files/` are gitignored.

## HPC execution (SLURM on Sol)

All `gpu_job_*.sh` scripts are ported to Sol. Each one:
- uses `--partition=ampere --account=cops --gres=gpu:1 --cpus-per-task=8`;
- launches Python as `PY="$HOME/bin/crun -e discoeb python"`;
- forwards CLI arguments to the Python script via `"$@"`;
- writes logs to `job_outputs/`.

```bash
sbatch emulator/gpu_job_train_sobolev.sh --output emulator/runs/model_x.pkl
squeue -u $USER
```

Sol gotchas:
- **Partition:** use `ampere` (c05n01, 8× A100, 48 CPUs, shared). `amper2` is reserved for another group.
- **Slurm 18.08:** request GPUs with `--gres=gpu:1`, not `--gpus`.
- **Never use a bare `srun`** inside a batch script. Nodes are shared (select/linear), so `srun` launches several copies. Call `$PY` directly.
- **Stale script:** `gpu_job.sh` at the repo root calls the non-existent `emulator/data_generation.py`. Use `emulator/training_data/gpu_job_generate.sh` instead.
- **Jupyter:**
  - The server runs from the shared env `/cfs/data/olsa2593/envs/jupyter` (JupyterLab 4, nbconvert).
  - Kernels "Python (discoeb)" and "Python (jaxemu)" are registered in `~/.local/share/jupyter/kernels`. To add an env: `uv pip install ipykernel` into it, then `python -m ipykernel install --user --name ENV`.
  - GPU server: `sbatch emulator/my_gpu_jupyter_job.sh`; the job log prints the ssh tunnel and the token URL.
  - Headless: `~/bin/crun -e jupyter jupyter nbconvert --execute --ExecutePreprocessor.kernel_name=discoeb ...`.
  - `discoeb2` (24.04 container) cannot be a kernel of this server.

GPU throughput on Sol matches Snellius: about 116 s to compile, then about 44 s per batch of 32 cosmologies × 420 k.

## Testing

```bash
~/bin/crun -e discoeb pytest                          # all tests (GPU recommended)
~/bin/crun -e discoeb pytest tests/test_background.py # single file
```

Tests validate against CLASS output and a stored v0.1.0 baseline:
- `test_background.py` checks xe, χ and H to about 1%.
- `test_perturbations.py` checks P(k) over 512 k in [1e-5, 1e2] Mpc⁻¹.

## Architecture

### Core physics (`src/discoeb/`)

1. **`background.py`**: integrates the conformal-time ODE and returns splines for H(a), χ(a) and xe(a). Entry point: `evolve_background()`.
2. **`thermodynamics_recfast.py`**: JAX port of Recfast 1.5, called from `evolve_background()`.
3. **`perturbations.py`**: synchronous-gauge perturbation solver.
   - `evolve_perturbations(param, aexp_out, kmodes=...)` returns `(y, kmodes, param)`. **This is a local modification:** it accepts an explicit `kmodes` array and returns 3 values.
   - `get_power(k, y, idx, param)` extracts P(k). `idx=4` is δ_m.
4. **`cosmo.py`**: neutrino momentum bins, neutrino background, angular diameter distance.

Numerics:
- **`spline_interpolation.py`**: cubic spline registered as a JAX PyTree.
- **`ode_integrators_stiff.py`**: Rodas5 / GRKT4 on Diffrax. The equations are stiff; update the Jacobian if the equations change.
- **`util.py`**: quadrature and gamma-function helpers.

### Emulator setup shared by all variants (`emulator/`)

- **Inputs:** 6 parameters `[ω_b, ω_cdm, h, n_s, ln10¹⁰A_s, z]` (`utils.COSMO_PARAM_NAMES`).
- **Fixed in the solver call** (`utils._compute_matter_power_impl`): w0 = −0.99, wa = 0, m_ν = 0.06 eV (one massive species), Ωk = 0.
- **LHS bounds** (`utils.DEFAULT_BOUNDS`):

  | ω_b | ω_cdm | h | n_s | lnAs | z |
  |---|---|---|---|---|---|
  | 0.01865–0.02625 | 0.05–0.255 | 0.64–0.82 | 0.84–1.1 | 1.61–3.91 | 0–5 |
- **k-grid:** 420 log-spaced points in [1e-5, 10] h/Mpc. Solver settings: rtol = atol = 1e-4.
- **Network:** CosmoPower-style MLP, 3×512, with learnable activation f(x) = (β + σ(αx)(1−β))·x. Inputs and outputs are standardised.
- **Training schedule:** 5-stage Adam, lr 1e-2 → 1e-6, batch 1024, patience 100 per stage, RMSE loss, float64. The default "joint optimizer" computes the weight and activation gradients in one backward pass. `--no-joint-optimizer` uses two passes and gives a **bit-identical** model, only slower: Adam is elementwise. The gain once credited to the joint optimizer was seed noise.
- **Always train on log10 P(k).** Legacy linear-P(k) training gave max errors of 1000% or more. See `emulator/jax_nn.py`'s docstring for the three bugs fixed relative to `jax_nn_legacy.py`.

### Data generation (`emulator/training_data/`)

- **Datasets** (all have keys `cosmo_params_samples` (N,6), `k_modes` (420,), `power_spectra` (N,420) and `dlogPk_dtheta` (N,420,6)):

  | File | Use |
  |---|---|
  | `training_data_10k.npz` | Training set (LHS seed 42, N = 10k) |
  | `training_data_disco_eb_custom_k.npz` | **Independent 4k test set** |
  | `training_data_10k_fast_jac.npz` | Same 10k cosmologies, Jacobians from the fast V7 method |

  The training and test sets use the same seed but different N, so they don't overlap.
- **Scripts:**
  - `generate_training_data.py`: LHS + batched DISCO-EB P(k).
  - `generate_jacobians.py`: `jit(vmap(jacfwd(log10 P)))` through the solver, about 0.13 Jacobians/s. Works in checkpointed slices.
  - **`generate_jacobians_fast.py`**: production V7 method, about 3.2× faster, about 6.6 h for 10k. It uses `prototype_fast_jacobians.make_jac_3lane`:
    - Only ω_b, ω_cdm and h tangents go through the ODE, sharing the Rosenbrock LU with iterative refinement.
    - The n_s, A_s and z columns are analytic.
    - Never use the `stop_gradient(W)` shortcut: it is 15–26% biased.
  - `prototype_extended_params.py`: the fast tricks also work with w0, wa and m_ν (3.6×).
  - `compare_eh_discoeb.py`: builds the DISCO-EB-matched Eisenstein–Hu reference.
  - `benchmark_*.py`: batch-size, Jacobian and projection throughput benchmarks.
- `emulator/EH/`: a sandbox on cheap jax_cosmo Eisenstein–Hu data, with parameters `[ω_b, ω_cdm, h, n_s, σ8, z]`. It was used to prototype Sobolev training.

### Training scripts

| Script | Target and loss |
|---|---|
| `train.py` | log10 P, value loss only (baseline) |
| `train_sobolev.py` | + λ·RMSE(J_pred − J_true). **Use `--jac-norm power --jac-alpha 1 --sobolev-lambda 3`** (equal relative weight per Jacobian column). This is the same loss as the older `--jac-norm rms_column` with λ ≈ 3.2. On upstream data at N = 10k it beats the default raw `--jac-norm none` on every metric: P(k) median 0.41×, ∂h and ∂z about 0.15×, gradient error 0.32×. Also `--deriv-agg logsum` and `--stop-on fn` (both tested, not better). See `emulator/loss_weighting/README.md` |
| `train_factorized.py` | log10 P = analytic reference A(θ) + MLP(ω_b, ω_cdm, h, z). `--reference primordial` (default), `eh` or `eh_no_growth`. The n_s and A_s gradients are exact |
| `train_factorized_sobolev.py` | Factorized + Sobolev on the residual Jacobian. **Its default `--reference eh` is not the best: pass `--reference primordial`** |
| `train_k_sobolev.py` | + λ_k·RMSE of the finite-difference d log P / d log k (best: λ_k = 0.3, order 2). Doesn't help θ-gradients |
| `train_full_sobolev.py` | θ- and k-Sobolev combined. The k-term's gain is within seed scatter |
| `jax_nn.py` / `run_jax_nn.py` | Original-style trainer (bugs fixed). `jax_nn_legacy.py` is the untouched original |
| `train_cpj.py` | CosmoPower-JAX class on dummy data. A dead end, with a suspected log/linear loss mismatch |

### Evaluation

- **`evaluate_factorized.py`** reads every pkl format: train.py 11/12-tuples, jax_nn 13-tuples and the `factorized_v1` dict. Use it for any comparison:
  ```bash
  sbatch emulator/gpu_job_evaluate_factorized.sh --models A.pkl B.pkl --labels a b --output-dir emulator/runs/eval_x
  ```
- **Outputs:**
  - `eval_summary.csv`: P(k) metrics. Use `median_abs_frac`, `p95_abs_frac`, `max_abs_frac` and `rms_frac`; ignore `r2_overall` and `rmse`.
  - `eval_deriv_summary.csv`: per-parameter Jacobian relative errors.
  - `eval_per_k.csv` and plots.
- **Jacobian relative errors blow up where J_true crosses zero.** The R² of the ln A_s column is meaningless for learned models, because J_true is a constant 1/ln 10. For gradient rankings, use `rescore_clean_metric.py` (RMS(J_pred − J_true)/RMS(J_true) per column).
- `evaluate.py` and `evaluate_sobolev.py` are older and don't load `factorized_v1`.
- `hessian_check.py` found Hessian supervision unnecessary for 6 parameters.

### pkl formats

| Format | Produced by |
|---|---|
| 12-tuple | `train.py` / `train_sobolev.py` / `train_k_sobolev.py` / `train_full_sobolev.py` (with the `scalar_output_bias` flag) |
| 11-tuple | Older `train.py` saves |
| 13-tuple | `jax_nn.py` (`log_transform` not stored; evaluators assume `True`) |
| dict with `format="factorized_v1"` | `train_factorized*.py`. Keys: weights, h_params, norm stats, `learned_idx`, `reference`, `k_modes`, `k_p` and, for Sobolev runs, `sobolev_lambda` and `jac_norm` |

## Faster data generation and the upstream study (Dec 2026)

- **`emulator/datagen_v2/`: exact, faster generators on our fork.**
  - Lanes sorted by a step-count predictor, and one-pass P+J via `custom_linear_solve` tangents.
  - About 2.7 spectra/s and 1.7 P+J/s on an A100, against 0.7 and 0.27 for production.
- **`emulator/datagen_v2/upstream/`: upstream DISCO-EB v2.5 (modax GPU kernels).**
  - It runs in a separate Ubuntu 24.04 container (`sol/crun24`) and env `discoeb2`.
  - About 131 spectra/s and 17 P+J/s in float64. The generator is `gen_upstream.py`: k fixed in 1/Mpc, P in Mpc³, exact z column.
- **The vanilla-vs-Sobolev study on upstream data:** results and figures in `emulator/datagen_v2/upstream/README.md` and `results/figs/`.
  - With cheap data, training time is about half the GPU budget.
  - With the default raw loss, value-only matched or beat Sobolev at equal GPU time. With equal relative column weights, Sobolev wins on gradients (h, z, overall) at about 1,000–1,300 GPU s, and value-only still wins on median P(k).

## Current state of results (4k test set, fractional |ΔP/P|)

| Model | median | p95 | max |
|---|---|---|---|
| `runs/model_discoeb_joint.pkl` (value only) | 1.8e-4 | 9.2e-4 | 2.1% |
| `runs/model_sobolev_discoeb_joint.pkl` (joint Sobolev) | 8.1e-5 | 3.1e-4 | 0.19% |
| **`runs/model_factorized_sobolev_primordial.pkl`** | **7.6e-5** | **2.9e-4** | **0.19%** |
| `runs/full_sobolev_klam_sweep/model_full_sobolev_kl0.05.pkl` | 7.2e-5 | 2.9e-4 | 0.22% |

- **Sobolev vs value-only:** clearly better, about 2–3× on median and p95, about 10× on max error, and about 20× on the ω_b gradient.
- **Among the Sobolev variants:** the differences are smaller than the **20–30% seed-to-seed scatter** (`runs/eval_full_sobolev_seed_check`). Claim a winner only with multi-seed runs.
- **Default choice:** `model_factorized_sobolev_primordial.pkl`. It is tied on P(k), has the lowest max and rms error, and its n_s and A_s gradients are exact by construction.
- **The EH reference** was *worse* than the primordial reference at N = 10k, contrary to `text_files/eh_reference_comparison.md`.
- **Error floor:** there is a shared floor of about 0.017%. The notes attribute it to solver noise at rtol = 1e-4, not to training-set size, so **scaling to 50k is unlikely to help**. Regenerating data at a tighter rtol is the suggested lever.
- **The max-error floor (upstream data) is in the test set:** every good model's worst errors (1.1–1.3e-3) sit at the same 4 test cosmologies at k > 7 /Mpc (`emulator/pca/README.md`). PCA output layers (`emulator/pca/`) did not help.
- **Data efficiency:** Sobolev with about 3k cosmologies matches value-only with 10k (`runs/scaling_analysis_v7`). With V7 Jacobians, Sobolev wins at equal GPU time.

## Known issues

- **Best weights not kept:** all trainers keep the *last* weights of each stage, not the best-validation ones. In the final stage this costs only 0–2% of validation loss (measured on the old N-scaling runs).
- **Sobolev early stopping follows the derivative term:** `val_total` is 45–500× the value loss at the end, so patience tracks the Jacobian plateau. Stopping on the value loss instead (`--stop-on fn`) changed nothing beyond seed scatter.
- **The step budget grows with N:** patience and max-epochs count epochs at batch 1024, so a 3k run gets about 3 steps per epoch and a 100k run about 88. This confounds curves across N.
- **Undocumented merge:** no script in the repo merges `jacobians_*.npz` slices into `training_data_10k.npz`.

## Open directions (from `text_files/` notes)

1. **Robust model ranking:** multi-seed (3–5) runs of the top Sobolev variants, plus a fresh untouched test set. λ and the reference were tuned on the current 4k test set.
2. **Loss weighting:** done 8 Dec 2026 (`emulator/loss_weighting/`).
   - The raw pooled loss put about 70% of each update on ∂ω_b and under 1% on h, n_s, A_s and z together. λ barely matters (±20% over 0.3–3).
   - Equal relative column weights (α = 1, λ = 3) win on every metric.
   - Still open: floored per-k weights; whether ∂ω_b (about 1.5e-3 in every Sobolev setting) is limited by solver noise in the Jacobians.
3. **Lower floor:** generate training data at rtol = 1e-5 to get below 0.017%.
4. **Factorize growth for z:** z is the hardest Jacobian column.
5. **Extend to 9 parameters:** add w0, wa and m_ν. The fast-Jacobian tricks are already validated for them. Keep w priors non-phantom.
6. **Faster Jacobian generation:** bucket k-modes by solver step count (about 85% of lane-steps are masked no-ops), for a possible further ~2×.
7. **Fisher / HMC:** `notebooks/paper_scripts/nb_discoeb_fisher_forecast_emu.ipynb` has the emulator Fisher forecast. Next is HMC with posterior comparison against the full solver.
8. **Training-loop fixes:** keep best-val weights, log the loss per Jacobian column, try float32 or `lax.scan` epochs, and choose a balanced Sobolev stopping criterion. The per-step host sync, the unjitted monitor and the per-stage retrace were fixed on 8 Dec 2026.

## Key technical notes

- **JAX deprecations:** `jnp.trapz` was removed, and the code uses `jax.scipy.integrate.trapezoid` with a fallback. jax_cosmo 0.1.0 emits SyntaxWarnings and `pkg_resources` deprecation warnings on import; these are harmless.
- **Batching:** `evolve_perturbations` vmaps over k-modes. Pass a fixed-size k-array for JIT.
- **LHS designs cannot be extended.** More samples need a new seed, then concatenation.
