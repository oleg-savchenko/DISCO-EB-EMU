# Upstream DISCO-EB v2.5 (modax GPU kernels): setup on Sol, speed and accuracy

Upstream DISCO-EB (cosmo-sims/DISCO-EB, PyPI `disco-eb` 2.5.0, 29 Nov 2026) is a rewrite built on **modax**, the ensemble ODE solver of arXiv 2609.35661:
- one Rodas5P trajectory per GPU thread, written as Numba-CUDA kernels called from JAX;
- forward sensitivities by Enzyme;
- the background, recombination and every (cosmology, k) perturbation solved in **one** kernel launch.

There is no lockstep `while_loop`: finished threads retire and their warp's slot is refilled.

Measured 2026-12-07 on one A100-PCIE-40GB (Sol, driver 550 / CUDA 12.4). All runs use 420 k-modes.

## Results

### Configurations

| | matched (used for every number below unless stated) | shipped (upstream defaults) |
|---|---|---|
| Kernel precision | **float64** (modax set to double; upstream forces single) | float32 |
| Radiation-streaming approximation | off (`RSA=0`) | on |
| ℓmax (photons, polarisation, massless ν, massive ν) | 11 each | 15 |
| Massive-ν momentum bins | 3 | 3 |
| rtol = atol | 1e-4 | upstream default |
| Massive-ν states in step control | no (upstream design: error weight 0) | no |

Matched P(k) is total matter (CDM + baryons + massive ν), built from the kept states with upstream's own quadrature.

### Speed

| Task | Upstream v2.5 matched | Our best (`datagen_v2`) | Current production |
|---|---|---|---|
| P(k) only, each cosmology at its own z | **134–146 cosmo/s** (B = 128–512) | 2.66 | 0.71 |
| P(k) + ∂/∂(ω_b, ω_cdm, h), batched jvp | **17.8–18.5 cosmo/s** (B = 128–256) | 1.73 | 0.27 |
| P(k) + ∂/∂(ω_b, ω_cdm, h), `vmap(jacfwd)` per cosmology | 5.7 cosmo/s (B = 128); runs out of memory at B = 512 | | |
| P(k) only, *shipped* configuration | 310 cosmo/s | | |

- **Spectra** are about **50× our best** and about 200× production.
- **Spectra + gradients** are about **11× our best**.
- **Gradients are relatively expensive upstream.** P+J costs about 7.6× spectra-only upstream, against 1.54× in our pipeline. Our pipeline's tangents reuse the primal LU, which dominates its cost. modax pays for each sensitivity column inside every thread.
- **Compile times:**
  - spectra: 15–30 s;
  - P+J: about 450 s at first, about 100 s for a new batch size.

  modax caches kernels on disk in `NUMBA_CACHE_DIR`.

### Accuracy

Against CLASS with precise settings (no fluid or streaming approximations, ℓmax = 30, tol 1e-7), on 8 test cosmologies × 420 k at their own z (`compare_codes.py`). Each cell is median / max of |P/P_CLASS − 1|; k bands in h/Mpc.

| Code | [1e-5, 0.01) | [0.01, 0.1) | [0.1, 1) | [1, 10) | all |
|---|---|---|---|---|---|
| ours, rtol 1e-4 (the existing training data) | 1.8e-4 / 1.7e-3 | 7.3e-4 / 6.5e-3 | 1.1e-3 / 7.4e-3 | 6.9e-3 / 1.3e-2 | 7.0e-4 / 1.3e-2 |
| ours, rtol 1e-6 | 1.5e-4 / 1.7e-3 | 7.6e-4 / 6.6e-3 | 1.1e-3 / 7.5e-3 | 6.9e-3 / 1.2e-2 | 7.2e-4 / 1.2e-2 |
| upstream matched, rtol 1e-4 | 5.2e-5 / 1.2e-3 | 1.3e-3 / 2.9e-3 | 1.4e-3 / 6.1e-3 | 6.8e-3 / 1.4e-2 | 4.1e-4 / 1.4e-2 |
| upstream matched, rtol 1e-6 | 4.9e-5 / 1.3e-3 | 1.4e-3 / 3.0e-3 | 1.4e-3 / 6.1e-3 | 6.8e-3 / 1.4e-2 | 4.7e-4 / 1.4e-2 |
| CLASS default precision | 1e-7 / 5.8e-4 | 3.0e-4 / 2.5e-3 | 8.3e-5 / 1.4e-3 | 7.8e-4 / 2.5e-3 | 1.3e-5 / 2.6e-3 |

- **Same accuracy class.** Both codes sit at the same distance from CLASS: 4–7e-4 median, with the same ~0.7% offset at k > 1 h/Mpc.
- **Tolerance doesn't move either code**, so the residual comes from the shared physics settings (ℓmax = 11, 3 ν bins), not from the solvers.
- **Upstream vs our stored data** (32 cosmologies): |ΔP/P| median 3.5e-4, max 7.8e-3. The ω_b and ω_cdm Jacobian columns agree at median 5e-4 and 1.5e-4.

### Truncation sweep: does a higher ℓmax or more ν bins buy precision? (`gpu_job_trunc_sweep.sh`)

Matched fp64, RSA off, rtol 1e-4. Speed is spectra at B = 256, each cosmology at its own z. Accuracy is median / max of |P/P_CLASS − 1| against CLASS precise on 8 cosmologies; k bands in h/Mpc.

| ℓmax (all hierarchies) | ν bins | cosmo/s | [0.01, 0.1) | [0.1, 1) | [1, 10) | all |
|---|---|---|---|---|---|---|
| 11 | 3 | 138 | 1.3e-3 / 2.9e-3 | 1.4e-3 / 6.1e-3 | 6.8e-3 / 1.4e-2 | 4.1e-4 / 1.4e-2 |
| 11 | 5 | 85 | 1.3e-3 / 2.9e-3 | 1.4e-3 / 6.1e-3 | 6.9e-3 / 1.4e-2 | 4.1e-4 / 1.4e-2 |
| 15 | 3 | 93 | 1.4e-3 / 3.2e-3 | 2.1e-3 / 3.2e-3 | 2.2e-3 / 7.7e-3 | 4.0e-4 / 8.0e-3 |
| 20 | 3 | 73 | 1.5e-3 / 4.0e-3 | 3.5e-3 / 6.2e-3 | 6.3e-3 / 9.0e-3 | 5.7e-4 / 9.0e-3 |
| 30 | 3 | 45 | 1.4e-3 / 3.8e-3 | 3.2e-3 / 4.1e-3 | 3.9e-3 / 4.8e-3 | 5.5e-4 / 4.8e-3 |
| 30 | 5 | 34 | 1.4e-3 / 3.8e-3 | 3.1e-3 / 4.0e-3 | 3.9e-3 / 4.7e-3 | 5.7e-4 / 4.7e-3 |

**What the sweep shows:**
- **ν bins do nothing:** 5 bins give the same P(k) as 3 and cost 1.6×.
- **The recombination code does nothing either.** CLASS precise with Recfast instead of its default HyRec differs from HyRec by at most 1.6e-4, and every row above is unchanged against it (`class_ref.py --recfast`, `compare_codes.py precise_recfast`).
- **ℓmax changes the error non-monotonically.** At ℓmax = 11 the truncation error partly cancels an offset, which is why the median looks good. The converged value (ℓmax = 30) is still **0.3–0.4% from CLASS at k > 0.1 h/Mpc**. That residual comes from neither truncation, tolerance nor recombination, so it is a systematic difference between the codes still to be found.
- **Cost is roughly linear in state size:** 3× slower at ℓmax = 30.

### Caveats for training data

1. **It is a different code.** Its P(k) differs from our existing datasets at the 1e-3 level. For the vanilla-vs-Sobolev study, the train sets and the test set must all come from the same generator; the existing 4k test set would have to be regenerated.
2. **k is shared per launch, in 1/Mpc.** `solve_eb` takes one concrete k grid for the whole batch. Our datasets use a fixed grid in h/Mpc, which gives a different grid in 1/Mpc for every cosmology. The clean fix is to switch the emulator to a fixed grid in 1/Mpc. With it:
   - the h column of the Jacobian becomes the derivative at fixed k[1/Mpc];
   - our current h column is at fixed k[h/Mpc], so it differs by the k-shift term. That is why the h-columns disagree in the accuracy runs.
3. **Derivatives hold the scale factor fixed.**
   - The n_s and A_s columns are analytic, as before.
   - The z column needs dδ_m/dτ from the kept velocities (θ and h′) via the equations of motion. This is doable but not implemented here.
4. **The shipped float32 configuration** is 2.3× faster for spectra, but its P(k) is further from ours (median 1e-3, 4.5e-3 at high k), and its sensitivity kernel failed to compile (`CUDAEnzymeError`). Not recommended.
5. **Budget accounting.** At these speeds, generating 10k spectra takes about 70 s and 10k P+J about 9 min. **Training time then dominates the GPU budget**, so an equal-budget vanilla-vs-Sobolev comparison must count training. Sobolev training is about 4–5× vanilla per epoch.

## Value-only vs Sobolev on upstream data (8 Dec 2026)

**Setup:**
- **Data** (`gen_upstream.py`):
  - k fixed in 1/Mpc, P in Mpc³;
  - each cosmology at its own z;
  - all 6 Jacobian columns: ω_b, ω_cdm and h by forward sensitivities; n_s and A_s analytic; z exact, from dδ_m/d ln a in the kernel;
  - training LHS seed 1, test LHS seed 2 (4096 cosmologies with Jacobians).
- **Cost:**
  - spectra 7.6 ms per cosmology (131/s), compile 32 s;
  - P+J 59.5 ms per cosmology (16.8/s), compile 518 s.
- **Training:** the stock `train.py` and `train_sobolev.py` (3×512, λ = 1, `--jac-norm none`), seeds 5 and 6.
  - Each configuration was trained twice: with the original trainers and with the fixed ones. The maths is the same, but the GPU round-off differs, so the two runs act as independent replicas.
  - GPU time uses the fixed trainers.
- **Scoring and plots:** `eval_study.py` writes `results/study_*.csv`; `plot_study.py` writes `results/figs/`.

**Results** (geometric means over the runs; gradient error is RMS(ΔJ)/RMS(J) averaged in quadrature over the 6 columns):

| | N | median \|ΔP/P\| | max \|ΔP/P\| | gradient error | GPU s (generation + training) |
|---|---|---|---|---|---|
| value-only | 3k | 6.3e-4 | 4.8e-2 | 2.3e-2 | 88 |
| value-only | 10k | 2.2e-4 | 1.1e-2 | 7.9e-3 | 164 |
| value-only | 30k | 5.9e-5 | 4.7e-3 | 2.6e-3 | 346 |
| value-only | 100k | 2.6e-5 | 1.6e-3 | 1.4e-3 | 1,053 |
| Sobolev | 3k | 3.5e-4 | 7.7e-3 | 7.8e-3 | 784 |
| Sobolev | 10k (2 runs) | 7.0e-5 | 1.8e-3 | 2.0e-3 | 1,315 |
| Sobolev | 30k | 1.9e-5 | 1.3e-3 | 8.4e-4 | 2,803 |

- **At equal N, Sobolev is about 3× more data-efficient on P(k)** and more on gradients, about 10× for ω_b and ω_cdm.
- **At equal GPU time, it isn't ahead.** Around 1,000–1,300 s, value-only at 100k matches or beats Sobolev at 10k on every metric. Upstream makes spectra 7.8× cheaper than P+J, and that removes Sobolev's data-cost advantage.
- **The high-budget end (Sobolev 30k at 2,800 s) has no value-only point at matching cost yet.** It needs about 250–300k spectra.
- **Seed and GPU scatter is large at small N:** Sobolev 3k spans 1.3e-4 to 1.1e-3 in median error.

## Setup on Sol (as done; nothing in our `discoeb` env changed)

Upstream needs glibc ≥ 2.38: `numba-enzyme-cuda` ships `manylinux_2_38` binaries. Our Ubuntu 22.04 container has 2.35, and Singularity 3.4.1 cannot pull current Docker images, so a second sandbox was built from Ubuntu's rootfs tarball.

1. **Container** `~/containers/ubuntu2404`:
   - Extract `ubuntu-base-24.04.5-base-amd64.tar.gz` (cdimage.ubuntu.com, SHA256 `e77b6f10…0a86`), excluding `dev/*`.
   - Copy `/etc/ssl/certs/ca-certificates.crt` from ubuntu2204.
   - Copy `.singularity.d/actions/` and `.singularity.d/env/{90-venv,99-base}.sh` from ubuntu2204.
   - Wrapper: `sol/crun24`, the same as `~/bin/crun` but pointing at this sandbox, and passing `SSL_CERT_FILE`.
2. **Source:** `git clone https://github.com/cosmo-sims/DISCO-EB` into `/cfs/data/olsa2593/sw/src/DISCO-EB` (v2.5.0, `0c10197`).
3. **Env** `/cfs/data/olsa2593/envs/discoeb2`, from upstream's `uv.lock`, Python 3.10:

   ```bash
   cd /cfs/data/olsa2593/sw/src/DISCO-EB
   sol/crun24 bash -c 'export PATH=/cfs/data/olsa2593/sw/bin:$PATH UV_PYTHON_INSTALL_DIR=/cfs/data/olsa2593/sw/python \
     UV_CACHE_DIR=/cfs/data/olsa2593/.cache/uv UV_PYTHON_INSTALL_BIN=0 \
     UV_PROJECT_ENVIRONMENT=/cfs/data/olsa2593/envs/discoeb2; uv sync --python 3.10 --extra cuda12 --no-dev'
   ```

   - **Why Python 3.10:** Python ≥ 3.11 locks `cuda-toolkit` 13.2, which needs driver ≥ 580; Sol has 550. Python 3.10 resolves to CUDA 12.9 wheels and JAX 0.6.2.
   - **Disk:** about 4.7 GB new (different JAX/CUDA wheels from `jaxemu`, so little is shared).
4. **modax bridge:** modax compiles a C++ XLA-FFI bridge with `g++` into `$TMPDIR` at first use. The 24.04 rootfs has no compiler, so it was prebuilt into `/cfs/data/olsa2593/.cache/modax_tmp` with the 22.04 container's g++ 11. Jobs must export `TMPDIR` to that path (`gpu_job_upstream.sh` does). Rebuild it if modax or JAX changes: run `_source()` from `modax._jax_numba_custom_call` in the 24.04 env, then run the generated `build_cmd.sh` with `~/bin/crun`.

## Files

| File | Purpose |
|---|---|
| `bench_upstream.py` | `speed` (spectra, P+J via `vmap(jacfwd)` or batched jvp) and `accuracy` (against our stored test set, saving predictions) |
| `class_ref.py` | CLASS references, run with `~/bin/crun -e jaxemu` |
| `tight_ours.py` | Our solver at a chosen rtol |
| `compare_codes.py` | The accuracy table above |
| `gpu_job_upstream.sh` | SLURM launcher (crun24 + discoeb2, TMPDIR, NUMBA_CACHE_DIR) |
| `results/` | JSON/npz outputs |
