# PCA-output emulators (`train_pca.py`, `eval_pca.py`)

**What it is.** The network predicts the coefficients of a PCA basis of log10 P, and log10 P = μ + Σ c_m V_m.
- **Basis:** centred SVD of the training rows.
- **Everything else matches `train.py` / `train_sobolev.py`:** the same 3×512 network, schedule, validation split and optimiser.
- **Losses** are computed on the reconstructed log10 P.
- **`--mode sobolev`** uses equal relative column weights, λ = 3 (the `loss_weighting` winner).

The PCA basis acts as a fixed linear output layer. The motivation was that, if the shared error floors were high-dimensional solver noise in the targets, a truncated basis would filter it out.

## Truncation error on the test set

Upstream data, basis fitted on 10k training rows:

| n_pca | median \|ΔP/P\| | max \|ΔP/P\| | ∂ω_b | ∂ω_cdm | ∂h | ∂z |
|---|---|---|---|---|---|---|
| 32 | 8.7e-6 | 7.6e-4 | 9.9e-4 | 1.5e-4 | 1.7e-4 | 2.6e-5 |
| 64 | 3.9e-6 | 2.9e-4 | 4.2e-4 | 7.2e-5 | 7.2e-5 | 1.1e-5 |
| 96 | 1.9e-6 | 1.3e-4 | 1.7e-4 | 3.8e-5 | 4.7e-5 | 7.0e-6 |

## Results

N = 10k, 3 seeds; geometric means; 8 Dec 2026.

| model | median | max | E_quad | ∂ω_b | ∂ω_cdm | ∂h | ∂z | train s |
|---|---|---|---|---|---|---|---|---|
| Sobolev, no PCA | **3.3e-5** | **1.4e-3** | **7.0e-4** | **1.5e-3** | **3.8e-4** | 6.9e-4 | 2.7e-4 | about 195 |
| Sobolev, PCA 32 | 4.0e-5 | 1.6e-3 | 1.0e-3 | 2.3e-3 | 6.2e-4 | 7.2e-4 | 2.9e-4 | 178 |
| Sobolev, PCA 64 | 4.1e-5 | 1.4e-3 | 9.6e-4 | 2.1e-3 | 6.1e-4 | 7.1e-4 | 2.6e-4 | 180 |
| Sobolev, PCA 96 | 4.3e-5 | 1.5e-3 | 1.0e-3 | 2.3e-3 | 6.7e-4 | 7.1e-4 | 2.6e-4 | 177 |
| value-only, no PCA | 1.8e-4 | **9.6e-3** | 6.9e-3 | **9.1e-3** | **3.4e-3** | 1.3e-2 | 3.2e-3 | about 55 |
| value-only, PCA 32 | **1.5e-4** | 1.8e-2 | 7.2e-3 | 1.3e-2 | 4.6e-3 | 1.1e-2 | 2.4e-3 | 64 |
| value-only, PCA 96 | 1.9e-4 | 2.4e-2 | 8.4e-3 | 1.5e-2 | 5.8e-3 | 1.2e-2 | 2.9e-3 | 64 |

**Verdict: PCA does not help for P(k).**
- **Sobolev:** PCA is 20–40% worse on the median and on the gradients, worst on ∂ω_b and ∂ω_cdm, and only about 10% faster.
- **Value-only:** PCA is about the same on the median and gradients, and 2× worse on the max error.
- **The number of components barely matters** (32 to 96), so truncation is not what limits accuracy. The coefficient output layer probably makes optimisation harder.
- **The error floors don't move.**

## Where the max-error floor comes from

The best models (value-only 300k, Sobolev α = 1 30k, both factorized variants) all have their largest test errors, 1.1–1.3e-3, at the **same four test cosmologies (indices 2158, 2412, 147, 2291), at the last 3–4 k-points (k = 7.2–8.2 /Mpc)**.
- The max \|ΔP/P\| floor is therefore a property of those test spectra at the top of the k-grid, most likely solver error there. It is not an emulator limit.
- Report max errors for k ≲ 5 /Mpc, or regenerate the highest-k test points at a tighter rtol, before reading anything into "max".
