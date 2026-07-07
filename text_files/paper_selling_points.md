# Paper Selling Points: Sobolev Emulator for DISCO-EB

## The core result

- Sobolev training reduces P(k) errors 3–10× and Jacobian errors up to 17× at only 4–5× training cost — a very favorable trade-off paid once at training time, benefiting every downstream inference run
- First P(k) emulator that explicitly targets and validates *gradient accuracy* ∂log P(k)/∂θ, not just function accuracy — this should arguably become the standard evaluation metric for any emulator used in gradient-based inference

## Why JAX makes this natural

- DISCO-EB is JAX-native → `jax.jacfwd` gives exact, machine-precision derivatives with no finite-difference bias or tuning of step sizes
- `jax.vmap` parallelises training data generation across cosmologies on a single GPU — the entire Jacobian batch is computed in one compiled call
- The emulator itself is a JAX function, so it composes freely with `jit`, `vmap`, `grad` — the trained emulator slots directly into any downstream JAX-based inference pipeline
- End-to-end differentiability: DISCO-EB → exact Jacobians → Sobolev training → differentiable emulator → gradient-based inference, all in one framework

## Derivative supervision as extra data

- Each cosmology contributes 1 P(k) vector + 6 Jacobian vectors, effectively providing 7× more supervision signal per simulation
- This suggests Sobolev training could achieve the same accuracy with fewer cosmologies — a data efficiency angle worth quantifying (train on 1k vs 10k with/without Sobolev)
- Some derivatives are known analytically: ∂log₁₀P/∂ln(A_s) = log₁₀(e) exactly (P ∝ A_s linearly), ∂log₁₀P/∂n_s ≈ log₁₀(k·h/k_pivot) — these could serve as free validation or reduce compute

## Downstream applications unlocked by gradient accuracy

- HMC/NUTS in NumPyro or BlackJAX: gradients of the log-likelihood flow through the emulator; a gradient-inaccurate emulator biases the sampler
- Fisher matrix forecasts via `jax.jacfwd(emulator)` — orders of magnitude faster than running through DISCO-EB, and now trustworthy
- Variational inference (ELBO gradients) and score-based methods that require ∇θ log P(k|θ)
- Differentiable forward models for simulation-based inference where gradients improve proposal efficiency

## Methodological contributions

- Introduces the normalised RMS Jacobian error per k-mode as an evaluation metric — reveals where in k-space gradient accuracy degrades (e.g. near BAO wiggles, at high k)
- The z Jacobian is hardest to learn (k-independent but nonlinear in z) — points to a general lesson about which parameter directions benefit most from derivative supervision
- Log-space training is essential: training on linear P(k) concentrates loss on large scales, giving O(10%) relative errors at high k; log-space gives <0.1% uniformly — this alone is a useful practical finding

## Generalisability

- The Sobolev training approach applies to any JAX-differentiable simulator beyond DISCO-EB: CMB Cℓ emulators, weak lensing power spectra, 21cm signals
- The methodology is simulator-agnostic: any code where you can call `jax.jacfwd` can generate derivative training data at modest extra cost
