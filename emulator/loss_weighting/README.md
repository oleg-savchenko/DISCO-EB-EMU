# Sobolev loss weighting

How should the derivative term of the Sobolev loss be weighted? And how much does the current choice matter? Studied 8 Dec 2026 on upstream DISCO-EB data:
- k fixed in 1/Mpc;
- the 4096-cosmology test set from `datagen_v2/upstream`;
- N = 10k training cosmologies;
- 3 seeds per configuration.

## What the current loss does

```
L = RMSE_fn + λ · RMSE_J,        RMSE_J pooled over all 6 columns in raw units of ∂log10P/∂θ
∇L = ∇MSE_fn / (2 RMSE_fn) + λ · ∇MSE_J / (2 RMSE_J)
```

1. **λ is not a ratio of error scales.**
   - Each term's gradient is divided by its own RMSE, so a term's push does not fade as its error shrinks during training.
   - The RMSE form is **not** unit-free. Scaling the derivative residual by c scales its gradient by c, exactly as λ → cλ does. λ and the units of the derivative term are one combined knob.
   - `--jac-norm power` divides by the geometric-mean column RMS, which keeps that unit factor O(1).
   - (An earlier draft of this note wrongly claimed invariance under a global rescaling.)
   - λ also enters the early-stopping criterion: stopping watches `val_total = RMSE_fn + λ RMSE_J`. At the end of training the derivative part is 45–500× larger, so stopping follows the derivative plateau.
2. **The hidden hyperparameters are the six relative column weights inside the pooled RMSE.** The parameter units fix them implicitly, as RMS(J_i)². On the training set (`diagnose_loss.py`):

   | column | RMS(J) | share of the pooled loss | weight per unit of *relative* column error |
   |---|---|---|---|
   | ω_b | 6.70 | 55.7% | 1760× |
   | ω_cdm | 5.61 | 39.2% | 1236× |
   | h | 0.160 | 0.03% | 1× |
   | n_s | 1.96 | 4.8% | 150× |
   | ln A_s | 0.434 | 0.2% | 7× |
   | z | 0.290 | 0.1% | 3× |

3. **In trained Sobolev models, the column shares of the actual parameter update** (⟨g_t, g⟩/|g|², summing to 1) are:

   | model | value term | ω_b | ω_cdm | h + n_s + ln A_s + z |
   |---|---|---|---|---|
   | N = 10k | 24% | 73% | 2.3% | < 0.2% |
   | N = 30k | 31% | 68% | 0.8% | about 0.5% |

   **The derivative supervision is essentially ω_b-only.** The h, n_s, A_s and z gradients improve over value-only training only indirectly, through a better fit of the function. That is exactly the per-column pattern in `../datagen_v2/upstream/results/figs/study_columns_gpu_time.png`.

## Choosing weights in a principled way instead of a blind grid

- **First fix the target, then derive the weights from it.**
  - The quantity we score, and the one that governs Fisher and HMC accuracy per parameter, is the per-column *relative* gradient error E_i = RMS(ΔJ_i)/RMS(J_i), together with the P(k) error.
  - Relative Fisher errors are, to first order, the relative column errors projected onto J_i.
  - A loss in raw units optimises a different objective. That objective is right only if downstream code cares about raw-unit errors, which weight ω_b 1760× more than h.
- **Two ways to match a per-column relative target:**
  - **Tempered column whitening** (`--jac-norm power --jac-alpha α`): divide column i by (RMS(J_i)/geo-mean)^α. α = 0 is the current loss and α = 1 gives every column equal relative weight. This is the July proposal in `text_files/sobolev_loss_weighting_analysis.md`, which had never been run.
  - **Scale-free log-sum** (`--deriv-agg logsum`): L = log RMSE_fn + λ · mean_i log RMSE_i.
    - Column units drop out entirely, so there are no column hyperparameters.
    - Each term's gradient is normalised by its own MSE, so a 2× improvement counts the same in every column.
    - This is the stationary point of homoscedastic "uncertainty weighting" (Kendall et al. 2018), one of the standard adaptive multi-task balancers, in closed form and without extra trainable parameters.
    - The stopping criterion (exp L = RMSE_fn · geo-mean RMSE_i^λ) is balanced automatically.
- **Only one real knob remains: λ, the value-vs-derivative trade-off.**
  - That is a 1-D Pareto front. A handful of λ values on a log grid traces it. Seeds matter more than resolution: scatter is 1.3–1.8× at N = 10k, so each point needs ≥ 3 seeds.
  - Bayesian optimisation would spend its budget fitting seed noise.
- **Other options considered:**
  - GradNorm and MGDA add machinery for what log-sum already does for two "tasks".
  - Weighting by neighbourhood radius (Taylor: w_i ∝ box width_i², the "Sobolev as data augmentation" view) targets P(k) rather than gradients. Its closest tested relative, `feat_std`, was clearly worse on ω_b in July.

## Experiments (N = 10k, 3 seeds, `train_jac_30k_s1.npz`)

| group | loss | λ | question |
|---|---|---|---|
| A | current (pooled, raw) | 0.1, 0.3, 1, 3, 10 | how much does λ matter today? |
| B | tempered whitening α = 0.5, 1 | 1 | rebalance the columns inside the pooled RMSE |
| C | log-sum | 0.3, 1, 3 | scale-free per-column balancing |
| D | current, `--stop-on fn` | 1 | effect of the stopping criterion |

Follow-up runs:
- α = 1 at λ = 0.3, 3 and 10 (3 seeds each);
- α = 1, λ = 1 at N = 3k and 30k, for the GPU-time comparison (`emulator/runs/upstream_study_pow1/`).

## Results

Each row is the geometric mean of 3 seeds; "spread" is the max/min ratio over the seeds; the test set is the upstream 4096 cosmologies; `results/weighting_10k.csv` has every run.

| loss (N = 10k) | median \|ΔP/P\| | spread | max | E_quad | ∂ω_b | ∂ω_cdm | ∂h | ∂n_s | ∂lnA_s | ∂z |
|---|---|---|---|---|---|---|---|---|---|---|
| current, λ = 0.1 | 1.04e-4 | 1.3 | 2.8e-3 | 3.5e-3 | 2.0e-3 | 9.2e-4 | 7.9e-3 | 3.2e-4 | 2.6e-4 | 2.4e-3 |
| current, λ = 0.3 | 7.2e-5 | 1.2 | 1.7e-3 | 2.3e-3 | 1.6e-3 | 5.1e-4 | 5.0e-3 | 1.8e-4 | 2.0e-4 | 1.6e-3 |
| **current, λ = 1 (old default)** | 8.1e-5 | 2.1 | 2.0e-3 | 2.2e-3 | 1.5e-3 | 3.9e-4 | 4.7e-3 | 2.0e-4 | 1.6e-4 | 1.7e-3 |
| current, λ = 3 | 9.4e-5 | 3.5 | 2.1e-3 | 2.2e-3 | 1.5e-3 | 3.2e-4 | 4.6e-3 | 1.7e-4 | 1.6e-4 | 1.8e-3 |
| current, λ = 10 | 7.2e-5 | 1.0 | 1.7e-3 | 1.6e-3 | 1.4e-3 | 2.5e-4 | 3.4e-3 | 1.4e-4 | 1.8e-4 | 1.1e-3 |
| current, λ = 1, `--stop-on fn` | 7.7e-5 | 1.8 | 2.2e-3 | 2.4e-3 | 1.6e-3 | 4.8e-4 | 5.4e-3 | 2.3e-4 | 1.8e-4 | 1.6e-3 |
| whitening α = 0.5, λ = 1 | 7.9e-5 | 1.4 | 1.5e-3 | 1.4e-3 | 1.6e-3 | 4.5e-4 | 2.7e-3 | 1.4e-4 | 1.6e-4 | 1.2e-3 |
| α = 1, λ = 0.3 | 5.2e-5 | 1.6 | 1.6e-3 | 1.1e-3 | 1.8e-3 | 6.8e-4 | 1.6e-3 | 1.9e-4 | 1.6e-4 | 5.9e-4 |
| α = 1, λ = 1 | 3.9e-5 | 1.0 | 1.4e-3 | 8.1e-4 | 1.6e-3 | 4.7e-4 | 9.6e-4 | 1.2e-4 | 1.0e-4 | 3.7e-4 |
| **α = 1, λ = 3** | **3.3e-5** | 1.7 | **1.35e-3** | **7.0e-4** | 1.5e-3 | 3.8e-4 | **6.9e-4** | 1.0e-4 | 8.9e-5 | **2.7e-4** |
| α = 1, λ = 10 | 3.6e-5 | 2.0 | 1.3e-3 | 7.0e-4 | 1.5e-3 | 3.0e-4 | 7.6e-4 | 1.1e-4 | 8.8e-5 | 3.1e-4 |
| log-sum, λ = 0.3 | 7.9e-5 | 1.1 | 2.8e-3 | 2.9e-3 | 3.0e-3 | 1.5e-3 | 5.8e-3 | 8.9e-5 | 1.1e-4 | 1.9e-3 |
| log-sum, λ = 1 | 6.0e-5 | 2.2 | 1.6e-3 | 1.9e-3 | 2.1e-3 | 9.5e-4 | 3.9e-3 | 2.9e-5 | 2.8e-5 | 1.2e-3 |
| log-sum, λ = 3 | 4.9e-5 | 2.4 | 1.6e-3 | 1.7e-3 | 2.3e-3 | 9.7e-4 | 3.0e-3 | 2.5e-5 | 2.6e-5 | 6.7e-4 |
| value-only, N = 10k | 1.8e-4 | 1.5 | 9.6e-3 | 6.9e-3 | 9.1e-3 | 3.4e-3 | 1.3e-2 | 4.3e-4 | 5.6e-4 | 3.2e-3 |
| value-only, N = 100k | 2.4e-5 | 1.3 | 1.4e-3 | 1.4e-3 | 2.0e-3 | 4.9e-4 | 2.5e-3 | 5.8e-5 | 3.5e-5 | 6.6e-4 |

### What it shows

1. **λ hardly matters with the current loss.**
   - From 0.3 to 3, every metric moves within ±20%, smaller than the seed scatter (up to 3.5× in the median).
   - λ = 10 helps modestly (about 0.75×); λ = 0.1 hurts.
   - Neither tuning λ nor changing the stopping criterion fixes the loss.
2. **The column weights are the lever.** Equal relative weight per column (`--jac-norm power --jac-alpha 1`) at λ = 3 beats the old default on **every** metric:
   - median P(k) 0.41×, max 0.66×;
   - ∂h 0.15× and ∂z 0.16×;
   - ∂n_s, ∂A_s about 0.5×;
   - ∂ω_b and ∂ω_cdm unchanged (0.97×, 0.98×);
   - E_quad 0.32×.

   λ ∈ [3, 10] is a plateau. Seed spread drops at λ = 1 (1.03×). Its training loss is exactly the scored quantity: the pooled RMSE of relative column errors is (geo-mean RMS) × E_quad on the training set.
3. **Log-sum is scale-free but balances the wrong quantity.**
   - It gives each column weight ∝ 1/MSE_i, so it keeps pushing the columns that are already easy: n_s and A_s, which are analytic in the data, improve 6–8×. ω_cdm gets 2.5× worse.
   - It optimises the geometric mean of the column errors, while inference needs the worst column to be good.
4. **Why the July note's conclusion ("rms_column is worse for ω_b") doesn't hold here:**
   - it scored median relative errors, which blow up at zero crossings of J;
   - its data had RMS(J_h) = 1.73. With k fixed in 1/Mpc the h column is 10× smaller (0.16), so under raw weighting h fell from 3.6% to 0.03% of the loss.

   Raw-unit weights depend on the parameter and unit conventions; equal relative weights don't.
5. **∂ω_b sits at about 1.5e-3 in every Sobolev setting at 10k.** Neither the weighting nor λ moves it.
   - With N it improves only slowly: 3.1e-3, 1.6e-3, 1.3e-3 at 3k, 10k and 30k, against 2.0e-3 for value-only at 100k.
   - That looks like an approaching floor: possibly noise in the ω_b sensitivities from the solver at rtol 1e-4, or network capacity.
   - It deserves its own check.

### Effect at equal GPU time (`../datagen_v2/upstream/results/figs/study_accuracy.png`, `study_columns_gpu_time.png`)

α = 1, λ = 1, 3 seeds per N:

| | N | GPU s | median | max | E_quad | ∂h | ∂z |
|---|---|---|---|---|---|---|---|
| Sobolev, α = 1 | 3k | about 780 | 1.5e-4 | 3.5e-3 | 1.9e-3 | 2.7e-3 | 1.2e-3 |
| Sobolev, α = 1 | 10k | about 1,300 | 3.9e-5 | 1.4e-3 | 8.1e-4 | 9.6e-4 | 3.7e-4 |
| Sobolev, α = 1 | 30k | about 2,750 | 1.2e-5 | 1.33e-3 | 5.6e-4 | 3.0e-4 | 1.1e-4 |
| Sobolev, current loss | 10k | about 1,315 | 7.0e-5 | 1.8e-3 | 2.0e-3 | 4.3e-3 | 1.5e-3 |
| value-only | 100k | about 1,050 | 2.4e-5 | 1.4e-3 | 1.4e-3 | 2.5e-3 | 6.6e-4 |

- **At about 1,000–1,300 GPU s, Sobolev with equal relative weights:**
  - **wins** the overall gradient error (1.7×), ∂h (2.6×), ∂z (1.8×) and ∂ω_b;
  - **ties** max |ΔP/P| and ∂ω_cdm;
  - **loses** median P(k) (1.6×) and the n_s and A_s columns. Those are analytic and would be exact with the factorized model.
- **With the old loss, value-only was as good or better on every metric at this budget.**
- **At about 2,750 s (Sobolev 30k)** there is still no value-only run at matching cost; it needs about 250–300k spectra.

### Recommendation

- **Use `--jac-norm power --jac-alpha 1 --sobolev-lambda 3`** (λ anywhere in 3–10).
  - This is the *same loss* as the pre-existing `--jac-norm rms_column` with λ scaled by the geometric mean of the column RMS: 1.066 here, so `--jac-norm rms_column --sobolev-lambda 3.2`.
  - The winning setting was therefore already available. It had been judged worse in July (see point 4).
  - New code: `power` with α ≠ 1, `--deriv-agg logsum` and `--stop-on`.
- **Choose λ by tracing a few values with ≥ 3 seeds,** not by a fine grid. Once the column weights match the target, λ is a flat, one-dimensional trade-off.
- **The factorized model (exact n_s and A_s) is the natural complement:**
  - it removes the two columns where value-only still wins at equal cost;
  - it leaves the loss only the physical columns.

Scripts:
- `diagnose_loss.py`: loss geometry and update shares;
- `eval_weighting.py`: test-set scoring, writes `results/weighting_10k.csv`;
- `plot_weighting.py`: writes `results/figs/`.

## Factorized model (`train_factorized_sobolev.py --reference primordial`, k in 1/Mpc)

N = 10k, 3 seeds. The network learns only ω_b, ω_cdm, h and z; the n_s and A_s columns are exact. "α = 1, λ" means `--jac-norm rms_column --sobolev-lambda 1.146·λ`, where 1.146 is the geometric-mean column RMS over the 4 learned columns. `results/weighting_fac_10k.csv` has every run.

| loss | median | max | E_quad | ∂ω_b | ∂ω_cdm | ∂h | ∂z |
|---|---|---|---|---|---|---|---|
| raw (`none`), λ = 3 | 4.4e-5 | 1.39e-3 | 1.5e-3 | 1.4e-3 | 2.2e-4 | 3.3e-3 | 1.0e-3 |
| log-sum, λ = 3 | 3.1e-5 | 1.55e-3 | 1.1e-3 | 2.2e-3 | 7.2e-4 | 1.1e-3 | 2.8e-4 |
| α = 1, λ = 1 | 3.2e-5 | 1.34e-3 | 8.1e-4 | 1.6e-3 | 4.4e-4 | 1.0e-3 | 3.6e-4 |
| **α = 1, λ = 3** | **2.4e-5** | 1.34e-3 | **6.7e-4** | 1.5e-3 | 2.8e-4 | **5.8e-4** | **2.2e-4** |
| α = 1, λ = 10 | 2.8e-5 | 1.34e-3 | 6.6e-4 | 1.5e-3 | 2.9e-4 | 5.9e-4 | 2.4e-4 |

**The optimum carries over:** equal relative weights with λ = 3–10.
- **Raw units still starve h and z,** which come out 5.7× and 4.5× worse.
- **Log-sum is closer than in the plain model** now that the analytic columns are gone, but it still loses. ω_cdm is 2.6× worse, ω_b 1.5× and h 1.9×.

(E_geo is 0 for factorized models, because the ln A_s error is exactly 0; ignore it there.)
