# Emulator project chronology

Reconstructed on 2026-12-07 from git history, preserved file modification times, `emulator/runs/` directories, eval CSVs and `text_files/` notes.

**Git only shows part of the history.** There are just 4 emulator commits, and each is a batch snapshot:

| Commit | Date | What it captured |
|---|---|---|
| `ef92360` | 7 Jul | About three weeks of earlier work |
| `a635f31` | 14 Jul | Fast Jacobians, factorized model, Fisher notebook |
| `dd31f48` | 21 Jul | EH reference, factorized Sobolev |
| `fadf56f` | 3 Dec | Scripts written on 21 Jul |

Active development ran from **17 Jun to 22 Jul 2026**. Nothing changed afterwards apart from the 3 Dec commit and the move from Snellius to Sol.

Unless noted, accuracy numbers are fractional |ΔP/P| on the independent 4k DISCO-EB test set (`training_data_disco_eb_custom_k.npz`).

---

## Phase 0: before June 2026
- **Base code:** upstream DISCO-EB (files dated 17 Mar 2026; the last upstream commit is from Oct 2025).
- **17 Mar:** `perturbations.py` patched. `evolve_perturbations` now accepts an explicit `kmodes` array and returns `(y, kmodes, param)`.
- **Prototypes:**
  - `emulator/os250814-minimal_batched_full_custom_k.ipynb` (the name suggests 14 Aug 2025).
  - `os250812-CPJ_training.ipynb`, which `jax_nn.py` references.
  - `old_scripts/data_generation_old.py`: hardcoded 20 × 500 batches, with parameters loaded from an existing npz.
  - `jax_nn_legacy.py`: the original training script.

## Phase 1: 17–19 Jun, getting it to run
- Jobs failed because the venv imported the installed `discoeb` 0.1.0 instead of the patched local copy. The fix was an editable install (`text_files/current_setup_analysis.md`).
- First models: `runs/model_train.pkl` and `runs/model_jax_nn.pkl`, trained on **linear** P(k).

## Phase 2: 2–3 Jul, fixing the baseline (biggest single improvement)
- **Data:** `training_data/generate_training_data.py` became a CLI script.
  - LHS seed 42, 10k cosmologies, 420 k in [1e-5, 10] h/Mpc.
  - Uses the shared `utils.compute_matter_power`.
- **Training:** `train.py` was written as a clean, flag-driven version of `jax_nn.py`, with `run_jax_nn.py` as a launcher. Three bugs in `jax_nn_legacy.py` were fixed:
  1. It trained on the full dataset, validation samples included.
  2. It redrew the train/validation split at every stage.
  3. It trained on linear P(k).
- **Linear P(k)** (2 Jul, `runs/seed_test`, `runs/eval_summary.csv`): median 0.2–0.8%, p95 10–20%, max >1000%.
- **log10 fix** (3 Jul, `runs/eval_log_fix`): `train.py` median **1.9e-4**, p95 8.8e-4, max 2.7%. This is `model_train_log_42.pkl`, the "best model" CLAUDE.md still names.
- `--scalar-output-bias` reproduced a quirk of the legacy script (a single scalar output bias). It was slightly worse.

## Phase 3: 3–5 Jul, Sobolev training, first on EH, then on DISCO-EB
**3–4 Jul, Eisenstein–Hu (EH) toy problem**
- `EH/generate_eh_data.py` generates data from jax_cosmo's EH formula, where Jacobians are cheap. Its parameters include σ8 instead of A_s.
- Sobolev vs standard: median 1.7e-4 → 4.8e-5, max 2.4% → 0.34% (`EH/runs/eval_sobolev_test`).
- λ sweep over 0.01–100: λ = 1 was best (`EH/runs/lambda_sweep`).
- Sobolev on 1k vs standard on 10k: the 1k Sobolev model was worse, median 1.0e-3 (`EH/runs/data_efficiency`).

**4–5 Jul, DISCO-EB Jacobians**
- `training_data/generate_jacobians.py` runs `jit(vmap(jacfwd))` through the solver, saving checkpoints in slices.
- It manages about 0.13 Jacobians/s, so 10k takes about 20 h.
- Outputs: `jacobians_0_4096.npz` and `jacobians_4096_10000.npz`, merged into `training_data_10k.npz`. The test set was regenerated with Jacobians.

**5 Jul, `train_sobolev.py` on DISCO-EB** (`runs/eval_sobolev_discoeb`)
- Median 2.2e-4 → 9.4e-5, max 2.96% → **0.20%**.
- ω_b Jacobian about 22× better.

## Phase 4: 6 Jul, training-loop experiments
- **Joint optimizer** (one backward pass for weights and activations): recorded as a small gain, Sobolev median 9.4e-5 → 8.1e-5, and kept.
  - **Correction (8 Dec 2026):** in the current trainers the joint and `--no-joint-optimizer` paths give **bit-identical** models. Both take the gradients at the same point, and Adam is elementwise. The recorded gain is therefore within the 20–30% seed scatter, unless an earlier non-joint path differed; there is no git history to check. The flag only saves a second backward pass.
- **MSE vs RMSE:** MSE was much worse (median 0.89%). RMSE kept.
- **`feat_std` Jacobian normalisation:** similar median, but max 0.38% and a worse ω_b gradient. Rejected.
- **Training-set size sweep**, 100 to 10k (`analyze_sweep_n_train.py`, `runs/sweep_n_train`):
  - Sobolev on about 3k matches standard on 10k.
  - At 10k, RMS error is 1.5e-4 (Sobolev) vs 7e-4 (standard).
- Also from this period:
  - `benchmark_codes.py`, which times CLASS, DISCO-EB and the emulator.
  - The `lr_scheduling.md` and `augmented_sensitivity_ode.md` notes.

## Phase 5: 7–14 Jul, fast Jacobians and the factorized model
### Data generation: the main speed-up
`training_data/prototype_fast_jacobians.py` went through variants V1–V7. They rely on three observations:
- Only ω_b, ω_cdm and h enter the ODE.
- The n_s, A_s and z columns can be computed analytically (z needs one extra right-hand-side call).
- All tangent lanes can share the Rosenbrock LU factorisation, kept exact by iterative refinement.

Two approaches were rejected: the `stop_gradient(W)` shortcut (15–26% bias) and the augmented-sensitivity ODE proposal.

**Results:**
- V7 is **3.2× faster**. The tricks still work with w0, wa and m_ν added, at 3.6× (`prototype_extended_params.py`).
- **9 Jul:** `hessian_check.py` showed Hessian supervision isn't needed for 6 parameters.
- **11 Jul:**
  - `benchmark_batch_size.py` was rewritten.
  - The random-projection benchmark found projections not worth it for data generation.
- **12–13 Jul:**
  - `generate_jacobians_fast.py` produced 10k Jacobians in about 6.6 h (vs about 20 h), saved as `training_data_10k_fast_jac.npz`.
  - With V7 data, Sobolev beats standard training at equal GPU time (`runs/scaling_analysis_v7`).

### Training
- **7 Jul, `train_factorized.py`:** log P = analytic primordial part (n_s, A_s) + network(ω_b, ω_cdm, h, z).
  - Value accuracy is the same as the joint model (median 1.71e-4 vs 1.79e-4).
  - The n_s and A_s gradients are exact.
  - A size sweep was also run (`runs/scaling_analysis_factorized`).
- **10 Jul:** Fisher-forecast notebook with the emulator (`notebooks/paper_scripts/nb_discoeb_fisher_forecast_emu.ipynb`).
- **13–14 Jul:**
  - Retraining on the fast-Jacobian data reproduced the earlier results.
  - `rms_column` and `rms_kcolumn` Jacobian weighting made the ω_b gradient 2–2.5× worse, so the raw Jacobian loss stayed the default (`runs/fast_jac_data_training`, `text_files/sobolev_loss_weighting_analysis.md`).

## Phase 6: 20–21 Jul, EH reference and factorized Sobolev
- `training_data/compare_eh_discoeb.py` builds an EH reference matched to DISCO-EB. `train_factorized.py` gained `--reference eh` and `--reference eh_no_growth`.
- `train_factorized_sobolev.py` applies Sobolev to the residual Jacobian (DISCO-EB Jacobian minus the reference's analytic Jacobian).
- In the three-way comparison the **primordial reference won**; both EH references were worse. The result, `model_factorized_sobolev_primordial.pkl`, is the best model overall.

## Phase 7: 21–22 Jul, Sobolev along k
- **`train_k_sobolev.py`** adds a d log P / d log k term.
  - λ swept over 0.01–0.5, at 2nd and 4th order.
  - Best: λ = 0.3 at 2nd order, median 1.23e-4 and max 0.69%, vs 1.79e-4 and 2.08% for value-only.
  - No gain on the gradients with respect to the cosmological parameters.
- **`train_full_sobolev.py`** combines the θ and k terms. A 3-seed check put the k-term's gain within seed scatter (`runs/eval_full_sobolev_seed_check`).
- The last run finished on 22 Jul at 00:49.

---

## Best model over time

| Date | Model | Median | p95 | Max |
|---|---|---|---|---|
| 2 Jul | linear P(k) | ~0.3–0.8% | 10–20% | >1000% |
| 3 Jul | log10 `train.py` | 1.9e-4 | 8.8e-4 | 2.7% |
| 5 Jul | Sobolev | 9.4e-5 | 3.4e-4 | 0.20% |
| 6 Jul | Sobolev + joint optimizer (a rerun: same maths, see Phase 4) | 8.1e-5 | 3.1e-4 | 0.19% |
| 21 Jul | factorized Sobolev (primordial) | 7.6e-5 | 2.9e-4 | 0.19% |
| 22 Jul | full θ+k Sobolev (λ_k = 0.05) | 7.2e-5 | 2.9e-4 | 0.22% |

There were two step changes:
- The log transform: about 10× on max error.
- Sobolev training: another about 10× on max error, and about 20× on gradients.

Everything after that is incremental. The notes attribute the remaining error floor of about 0.017% to the solver tolerance (rtol = 1e-4).

## Data-generation lineage

| Date | Script | What changed |
|---|---|---|
| ≤ 2025 | notebook, `old_scripts/data_generation_old.py` | Hardcoded batches, P(k) only |
| 2 Jul | `generate_training_data.py` | CLI, LHS seed 42, 10k × 420 k |
| 3 Jul | `EH/generate_eh_data.py` | Cheap EH values and Jacobians, used as a sandbox |
| 4 Jul | `generate_jacobians.py` | Full `jacfwd` through DISCO-EB, ~0.13 jac/s |
| 7–12 Jul | `prototype_fast_jacobians.py` → `generate_jacobians_fast.py` | V7: shared LU + analytic columns, ~0.42 jac/s (3.2×) |
| 20 Jul | `compare_eh_discoeb.py` | EH reference matched to DISCO-EB, for the factorized model |

## Training-script lineage

| Date | Script | What changed |
|---|---|---|
| ≤ 2025 | `jax_nn_legacy.py` | Original: linear P(k), leaky train/validation split |
| 3 Jul | `jax_nn.py`, `train.py` | Bugs fixed, log10 target, flag-driven |
| 3–5 Jul | `train_sobolev.py` | + λ·RMSE on ∂log P/∂θ |
| 6 Jul | `train.py --joint-optimizer` | One backward pass for weights and activations (same model as two; only faster) |
| 7 Jul | `train_factorized.py` | Analytic n_s/A_s part + learned residual |
| 14 Jul | `train_sobolev.py --jac-norm` | `feat_std` / `rms_column` / `rms_kcolumn` options (all worse than raw) |
| 20–21 Jul | `train_factorized.py --reference`, `train_factorized_sobolev.py` | Choice of reference, Sobolev on the residual |
| 21 Jul | `train_k_sobolev.py` | Smoothness term along k |
| 21–22 Jul | `train_full_sobolev.py` | θ and k Sobolev terms combined |

## 8 Dec 2026: trainer review (`train.py`, `train_sobolev.py`)
- **Joint optimizer:** a no-op for the result (see Phase 4).
- **Per-epoch overhead removed**, with bit-identical weights (verified on CPU with the old and new scripts):
  - The Sobolev train-loss monitor ran outside `jit`. Old N-scaling runs spent about 49 ms per epoch on fixed costs, against 7.5 ms per step: about 40% of training time at 10k and about 70% at 3k.
  - Batch losses no longer force a host sync every step.
  - The learning rate is set as a strong float64, so a stage change no longer retraces `update_step`.
- **Labels and guards:**
  - The trainers save the npz's `cosmo_params_names`. The fallback is the DISCO-EB names (no more "sigma8").
  - `train_sobolev.py` refuses `--no-log-transform`, which would mix ∂P/∂θ with ∂log10P/∂θ.
- **Measured, not changed:**
  - Keeping the last weights costs 0–2% of validation loss in the final stage.
  - Sobolev early stopping is driven by the derivative term (45–500× the value term).
  - Patience counted in epochs makes the optimizer-step budget grow with N.

## 8 Dec 2026: Sobolev loss weighting (`emulator/loss_weighting/`)
- **Diagnosis:**
  - The pooled raw derivative RMSE weights columns by RMS(J_i)². Per unit of relative error that is ω_b 1760×, ω_cdm 1236×, n_s 150×, A_s 7×, z 3×, h 1×.
  - In trained models ∂ω_b drives about 70% of each update, and h + n_s + A_s + z together under 1%.
- **λ sweep of the raw loss (0.1–10, 3 seeds):** everything within ±20% over 0.3–3. Stopping on the value loss changes nothing.
- **Winner: equal relative column weights** (`--jac-norm power --jac-alpha 1`, λ = 3; λ 3–10 is a plateau).
  - Against the raw loss: median P(k) 0.41×, max 0.66×, ∂h 0.15×, ∂z 0.16×, E_quad 0.32×, ∂ω_b and ∂ω_cdm unchanged.
  - Log-sum (scale-free) over-polishes n_s and A_s, and ω_cdm gets 2.5× worse.
- **At equal GPU time on upstream data,** Sobolev at 10k (α = 1) now beats value-only at 100k on gradients (1.7×), ∂h and ∂z, ties on max, and loses on median P(k) (1.6×).
- **The July note's verdict against `rms_column` was an artefact** of its metric (median relative error) and of the old h-column scale.

