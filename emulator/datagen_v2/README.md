# datagen_v2: faster, exact generation of P(k) and ∂P/∂θ

The goal is to make the generation GPU cost as small as possible for the vanilla-vs-Sobolev comparison at equal GPU budget, without approximations.

All numbers in this report:
- were measured on Sol, on one A100-PCIE-40GB, in steady state (after compilation), on cosmologies from the 4k test set;
- use the same physics and numerics as the existing data: Rodas5, rtol = atol = 1e-4, lmax = 11, nqmax = 3, float64, max_steps = 2048, Recfast.

Measured 2026-12-07.

## Results

| What is generated | Pipeline | cosmologies/s | s / cosmology | 10k cosmologies | Speed-up |
|---|---|---|---|---|---|
| P(k) only | production (`generate_training_data.py`, lockstep batches of 32) | 0.71 | 1.41 | 3.9 h | 1× |
| P(k) only | **`generate_spectra.py`** (pool 512, 6144 lanes/chunk) | **2.66** | **0.376** | **1.04 h** | **3.75×** |
| P(k) + all 6 Jacobian columns | old route: spectra run + V7 Jacobian run (`generate_jacobians_fast.py`) | 0.27 | 3.74 | 10.4 h | 1× |
| P(k) + all 6 Jacobian columns | **`generate_spectra_jacobians.py`** (one pass, pool 512, 4096 lanes/chunk) | **1.73** | **0.578** | **1.6 h** | **6.5×** |

- **Compilation** is paid once per job: about 80 s for spectra and about 270 s with Jacobians.
- **Per-sample cost of Sobolev data relative to vanilla data** falls from **2.65×** (3.74 / 1.41 s) to **1.54×** (0.578 / 0.376 s).
- **The two outputs are interchangeable.** The P(k) written by the P+J generator is statistically the same as the spectra-only generator's, so a Sobolev set also serves as a vanilla set for the same cosmologies.

## Where the time went (profile, `bench.py profile`)

1. **Lockstep waste.**
   - `jit(vmap(vmap(diffeqsolve)))` runs all 32 × 420 lanes in one `while_loop` until the slowest lane finishes.
   - Attempted steps per lane: mean 152, median 82, max 755. Only **21%** of lane-steps did useful work.
   - Step count is **not monotone in k**. Mean steps per k-decile are 10, 11, 17, 29, 56, 131, 326, 452, 173, 310. It falls strongly with z (correlation −0.81).
2. **Per-step cost.** One Rodas5 step for 13,440 lanes takes 59 ms:

   | Part | Time | Share |
   |---|---|---|
   | `lu_factor` of the 81×81 W matrix | 40 ms | **68%** (about 60 GFLOP/s, under 1% of FP64 peak) |
   | 8 triangular solves | 14.5 ms | |
   | `jacfwd` Jacobian (81 jvps) | 7.6 ms | |
   | Each right-hand-side evaluation | about 1 ms | |

3. **Background and Recfast** take 3% of the time. **`DirectAdjoint` vs `ForwardMode`** makes no difference (44.1 vs 43.6 s per batch).

## What changed (all exact)

### 1. Sorted lanes (`engine.py`): 3.75× for spectra

- **Lanes.** Each pool of cosmologies (default 512) is split into pool × 420 independent lanes, one per (cosmology, k). Each lane runs the production per-mode solve unchanged.
- **Ordering.** Lanes are sorted by a **learned step-count predictor**: a per-k regression of log(steps) on z, z², log(1+z), h, ω_cdm and ω_b. Its median error is 2.4% (p95 11%). It was fitted in `analyze_steps.py` on 96 test cosmologies and is refitted online after every pool.
- **Chunks.** The sorted lanes are cut into chunks of 4–6k lanes. Each chunk is its own vmapped `while_loop`, run through `lax.map`, so there is one compile however many chunks there are.
- **Effect.** Lane utilization rises from 21% to **83–85%**.
- **Best settings:**

  | | Chunk size | Pool 128 | Pool 256 | Pool 512 |
  |---|---|---|---|---|
  | Spectra (cosmologies/s) | 4–8k lanes | 1.82 | 2.27 | 2.66 |
  | P+J (cosmologies/s) | 4096 lanes | | 1.55 | 1.73 |

  Chunks of 16,384 lanes are worse (1.22 cosmologies/s), because there are too few chunks to sort into.

### 2. One-pass P(k) + Jacobian with `custom_linear_solve` tangents (`solvers.py`, mode `lu_cls`)

- Each Rosenbrock stage solve is wrapped in `lax.custom_linear_solve`. It uses the primal LU, plus a Jacobian-free mat-vec W·x = x/(dt·γ) − J·x (one jvp).
- **Primal.** The primal is the production computation unchanged: one LU, one `lu_solve` per stage, no extra work.
- **Tangent.** The tangent is the exact implicit derivative dk = W⁻¹(d rhs − dW·k), reusing the LU. dW·k is a Hessian-vector product, so there is no O(n³) work per tangent.
- **Tangent directions.**
  - ω_b, ω_cdm and h go through the ODE. Each direction perturbs that parameter in *every* cosmology of the pool at once; lanes are independent, so there is no cross-talk.
  - The n_s, ln10¹⁰A_s and z columns are analytic, as in V7.
- **Compared with V7.** V7 has a "SharedLU refinement" primal (k₀ + LU⁻¹(rhs − W k₀)) that adds about 56% to the primal cost, and only gives J, so spectra need a separate run. `lu_cls` does neither.
- **Cost.**
  - At the same lockstep batch of 32: P+J in **64.3 s** against 43.6 (spectra) + 74.7 (V7) = **118 s**, so **1.84×**.
  - Together with the sorted lanes: **6.5×**.

### Tried and rejected

| Idea | Result |
|---|---|
| Explicit W⁻¹ instead of triangular solves (`inv_cls`) | 15% *slower* (50.6 vs 43.6 s), and round-off changed the step count in 23% of lanes |
| Larger chunks (≥16k lanes) | Too few chunks to sort into, so slower |
| `ForwardMode` instead of `DirectAdjoint` for spectra | No gain |

## Accuracy (`validate.py`, 512 test cosmologies × 420 k)

Deviations |ΔP/P| against the stored production test set (generated on Snellius):

| | median | p99 | p99.9 | max | fraction > 1e-4 |
|---|---|---|---|---|---|
| **Production pipeline rerun on Sol** (the noise floor) | 9.4e-11 | 2.8e-6 | 9.8e-5 | 1.5e-3 | 0.099% |
| `generate_spectra.py` | 1.1e-10 | 2.9e-6 | 9.5e-5 | 1.7e-3 | 0.093% |
| `generate_spectra_jacobians.py`, P(k) | 9.9e-11 | 2.8e-6 | 9.3e-5 | 1.3e-3 | 0.092% |

**Interpretation:**
- The solver is deterministic: the same program run twice on the same GPU is bit-identical.
- Any change of batch layout (another GPU, another JAX version, or sorted lanes) changes round-off. In about 20–25% of lanes that flips an accept/reject decision.
- The result moves by the solver's own truncation error at rtol = 1e-4: mostly below 1e-5, rarely about 1e-3.
- The new generators' deviations are **statistically indistinguishable** from the production code's own rerun noise.

**Jacobians against stored** (|ΔJ| / RMS of the column):

| Column | median | p99 | max |
|---|---|---|---|
| ω_b, ω_cdm, h | about 5e-11 | 2–8e-5 | ≤ 3e-2 (rerun noise of the same kind) |
| n_s, ln A_s | exact (≤ 1e-15) | | |
| z | 2e-7 | | 1e-2 |

The z column is the analytic one shared with V7. The old notes measured it closer to finite-difference truth than the stored autodiff column (4e-6 vs 1.2e-5).

**The existing 4k test set stays valid** as the test set for data from these generators.

## Usage

Run inside the Sol container; the job script handles this.

```bash
# vanilla set
sbatch emulator/datagen_v2/gpu_job_generate.sh generate_spectra.py \
    --num-samples 10000 --seed 42 --output ../training_data/spectra_v2_10k.npz
# Sobolev set on the same cosmologies (one pass gives P(k) + all 6 columns)
sbatch emulator/datagen_v2/gpu_job_generate.sh generate_spectra_jacobians.py \
    --params-from ../training_data/spectra_v2_10k.npz --output ../training_data/spectra_jac_v2_10k.npz
```

- **Output keys:** the same as the existing datasets (`cosmo_params_samples`, `k_modes`, `power_spectra`, `dlogPk_dtheta`). They also record:
  - `steps`: attempted steps per lane;
  - `pool_seconds`: steady GPU seconds per pool;
  - `compile_seconds`;
  - `config`.
- **GPU budget accounting** can be read directly from `pool_seconds` and `compile_seconds`.
- **Resuming:** resubmitting the same command resumes from the last finished pool.
- **Several GPUs:** split a run with `--start`/`--count` to cut wall time; GPU time is unchanged.

## Implications for the equal-GPU-budget comparison

- **Per-sample costs to use** (A100-40GB):
  - vanilla: c_P = 0.376 s per cosmology, plus 80 s compile per job;
  - Sobolev: c_PJ = 0.578 s per cosmology, plus 270 s compile per job.
- **Budget ratio:** at equal budget, Sobolev now gets 1/1.54 = **65%** as many cosmologies as vanilla (previously 38%). Each one carries 7× the supervision signal. This shifts the existing `plot_equal_gpu_time.py` comparison further toward Sobolev; that plot should be redone with these costs.
- **Training time:** `plot_equal_gpu_time.py` counts generation time only (compile + N·c). Sobolev training costs about 4–5× vanilla per epoch, so at 1–2 h of generation per 10k, training is no longer negligible. Either log training GPU time too and use generation + training, or state explicitly that the budget is generation only.

## Remaining levers (not implemented)

| Lever | Expected gain | Notes |
|---|---|---|
| **Custom batched LU / triangular-solve kernel** (Pallas-Triton or a CUDA FFI kernel; one matrix per thread block in shared memory) | up to about 2× | LU + solves are now about 80% of the per-step time, and run at under 1% of FP64 peak. Exact up to round-off (keep partial pivoting). The biggest exact lever left; about a day of kernel work plus validation. |
| **Dynamic lane refill** (a hand-written step loop that gives a finished lane the next (cosmology, k) task) | about 1.2× (utilization 83% → about 98%) | Needs diffrax's PID controller and endpoint logic reimplemented faithfully. |
| **Sparse Jacobian colouring / static-pattern LU** (as modax does) | — | Combines with the LU kernel above. The Boltzmann hierarchies are near-banded with a dense border. |
| **Several redshifts per solve** | about the number of redshifts per solve | Exact if the steps land on the output times; the current `LocalLinearInterpolation` dense output is *not* accurate enough. A design change: z stops being an independent LHS dimension. |
| **Upstream DISCO-EB v2.5**: installed and **measured**, see [`upstream/README.md`](upstream/README.md) | Spectra **about 50×** our best, P+J **about 11×** our best | Configured with float64 kernels, no radiation-streaming approximation, ℓmax = 11 and 3 ν bins, it reaches 134–146 spectra/s and 18.5 P+J/s on our A100, at the same accuracy against CLASS as our solver. It is a different code (differs from our data by about 1e-3), takes k in 1/Mpc shared per batch, and its z-derivative is not implemented. Generation becomes cheap enough that training time dominates the GPU budget. |

## Files

| File | Purpose |
|---|---|
| `generate_spectra.py`, `generate_spectra_jacobians.py` | The two generators (thin wrappers around `datagen.py`) |
| `datagen.py` | Runner: LHS or `--params-from`, pools, online predictor refit, checkpoint/resume, GPU-time bookkeeping |
| `engine.py` | Sorted-lane solve; `make_spectra`, `make_value_and_jac` |
| `solvers.py` | `Rodas5Flex`: modes `lu` (production), `lu_cls` (exact cheap tangents), `inv_cls` (rejected) |
| `common.py` | Shared per-cosmology helpers (reuses `training_data/prototype_fast_jacobians.py`) |
| `bench.py`, `analyze_steps.py`, `validate.py` | Benchmarks, lockstep analysis, accuracy validation; results in `results/` |
| `gpu_job_bench.sh`, `gpu_job_generate.sh` | SLURM launchers for Sol |
