# Sobolev loss: the maths

Companion to [`README.md`](README.md); the experiments and numbers are there.

## Notation

For a cosmology $\theta_n$ with 6 parameters and the $K = 420$ points $k_j$ of the k-grid:

| symbol | meaning |
|---|---|
| $y_{nj} = \log_{10} P(k_j;\theta_n)$ | training target |
| $f_j(\theta)$ | network output for $\log_{10} P(k_j)$, in dex (inputs standardised, output de-standardised) |
| $J_{nji} = \partial \log_{10} P(k_j) / \partial \theta_i$ | data Jacobian, $i \in \{\omega_b, \omega_{cdm}, h, n_s, \ln 10^{10}A_s, z\}$ |
| $\hat J_{nji} = \partial f_j / \partial \theta_i$ | network Jacobian (`jacfwd` through the MLP) |
| $R_{nji} = \hat J_{nji} - J_{nji}$ | derivative residual |
| $\lambda$ | weight of the derivative term |

All sums run over a minibatch of $B = 1024$ cosmologies.

## 1. Value loss (the same in every variant)

$$
L_{fn} \;=\; \sqrt{\frac{1}{BK}\sum_{n=1}^{B}\sum_{j=1}^{K}\big(f_j(\theta_n) - y_{nj}\big)^2}
$$

- **It measures fractional error.** $\Delta P/P \approx \ln 10\,\Delta\log_{10}P$, so a constant dex error is a constant fractional error at every $k$.
- **Why RMSE rather than MSE.** The gradient is
  $$
  \nabla L_{fn} = \frac{\nabla\,\mathrm{MSE}_{fn}}{2\,L_{fn}}.
  $$
  When the residuals shrink by a factor $s$, $\nabla\mathrm{MSE}_{fn}$ shrinks by $s$, but so does $L_{fn}$. The push does not fade as training converges.

## 2. Per-column derivative errors

Every derivative loss is built from

$$
\mathrm{MSE}_i = \frac{1}{BK}\sum_{n,j} R_{nji}^2,
\qquad
\mathrm{RMS}(J_i) = \sqrt{\frac{1}{NK}\sum_{n,j} J_{nji}^2},
\qquad
E_i = \frac{\sqrt{\mathrm{MSE}_i}}{\mathrm{RMS}(J_i)} .
$$

$\mathrm{RMS}(J_i)$ is a constant computed once on the training set. $E_i$ is the relative error of column $i$, the metric we score. The figures also report

$$
E_{quad} = \sqrt{\tfrac{1}{6}\textstyle\sum_i E_i^2}\quad\text{(dominated by the worst column)},
\qquad
E_{geo} = \Big(\textstyle\prod_i E_i\Big)^{1/6}.
$$

## 3. Current loss: `--jac-norm none`, pooled

$$
L = L_{fn} + \lambda\, L_J,
\qquad
L_J = \sqrt{\frac{1}{6}\sum_i \mathrm{MSE}_i}
    = \sqrt{\frac{1}{6}\sum_i \mathrm{RMS}(J_i)^2\, E_i^2}.
$$

The relative errors therefore enter with weights $w_i = \mathrm{RMS}(J_i)^2$, set purely by the parameter units:

| | $\omega_b$ | $\omega_{cdm}$ | $h$ | $n_s$ | $\ln A_s$ | $z$ |
|---|---|---|---|---|---|---|
| $\mathrm{RMS}(J_i)$ | 6.70 | 5.61 | 0.16 | 1.96 | 0.43 | 0.29 |
| $w_i / w_h$ | 1760 | 1236 | 1 | 150 | 7 | 3 |

## 4. What $\lambda$ does

$$
\nabla L \;=\; \frac{\nabla\,\mathrm{MSE}_{fn}}{2\,L_{fn}}
\;+\; \lambda \sum_i \frac{\tfrac16\,\nabla\,\mathrm{MSE}_i}{2\,L_J}.
$$

- **Between the two terms.** Each term is divided by its own RMSE, so neither push fades during training, and $\lambda$ sets their balance.
- **The balance also depends on units.** Replacing $R \to cR$ multiplies $L_J$ and its gradient by $c$, which is the same as $\lambda \to c\lambda$.
- **Inside the derivative term.** All six columns share the same factor $1/L_J$, so their relative weights stay at $w_i$ whatever $\lambda$ is.

$\lambda$ can only trade $P(k)$ accuracy against the derivatives as a block; it cannot rebalance the columns. With the current loss, $\partial\omega_b$ drives about 70% of each update and $h$, $n_s$, $A_s$ and $z$ together under 1%.

## 5. The options

### 5a. Rescale the columns before pooling (`--jac-norm`)

Replace $R_{nji} \to s_i R_{nji}$:

$$
L_J = \sqrt{\frac{1}{6}\sum_i s_i^2\,\mathrm{RMS}(J_i)^2\,E_i^2},
\qquad
g = \Big(\textstyle\prod_i \mathrm{RMS}(J_i)\Big)^{1/6}.
$$

| option | $s_i$ | weight on $E_i^2$ | comment |
|---|---|---|---|
| `none` (current) | $1$ | $\mathrm{RMS}(J_i)^2$ | $\omega_b \gg \dots \gg h$ |
| `rms_column` (existing) | $1/\mathrm{RMS}(J_i)$ | $1$ | $L_J = E_{quad}$: all columns equal |
| `power`, $\alpha$ (new) | $\big(g/\mathrm{RMS}(J_i)\big)^{\alpha}$ | $g^{2\alpha}\,\mathrm{RMS}(J_i)^{2-2\alpha}$ | $\alpha=0$ is `none`; $\alpha=1$ is $g\times$`rms_column` |

Two existing per-$k$ variants were not rerun:

- `feat_std`: $s_{ji} = \sigma_{\theta_i}/\sigma_y(k_j)$. This weights each column by how much $P$ moves across the prior box: $z$ dominates and $\omega_b$ nearly vanishes.
- `rms_kcolumn`: $s_{ji} = 1/\mathrm{RMS}_n(J_{nji})$. This over-weights the $k$ where a column crosses zero.

### 5b. Log-sum aggregation (`--deriv-agg logsum`, new)

$$
L = \log L_{fn} + \frac{\lambda}{6}\sum_i \log\sqrt{\mathrm{MSE}_i}
  = \log\!\Big[L_{fn}\,\Big(\textstyle\prod_i \sqrt{\mathrm{MSE}_i}\Big)^{\lambda/6}\Big],
$$

$$
\nabla L = \frac{\nabla\,\mathrm{MSE}_{fn}}{2\,\mathrm{MSE}_{fn}}
         + \frac{\lambda}{6}\sum_i \frac{\nabla\,\mathrm{MSE}_i}{2\,\mathrm{MSE}_i}.
$$

- **Fully unit-free.** A constant factor in any column only adds a constant to $L$.
- **But each term is weighted by $1/\mathrm{MSE}$,** so the columns that are already accurate get the strongest push. It minimises the geometric mean of the column errors.
- This is the stationary point of homoscedastic uncertainty weighting (Kendall et al. 2018).

### 5c. Stopping criterion (`--stop-on`, new)

- **Default:** patience watches $L$ on the validation set, which the derivative term dominates.
- **`--stop-on fn`:** patience watches $L_{fn}$ alone. In the sweep this made no measurable difference.

## 6. The winner

`--jac-norm power --jac-alpha 1 --sobolev-lambda 3`:

$$
\boxed{\;L = L_{fn} + \lambda\, g\,\sqrt{\tfrac16\textstyle\sum_i E_i^2}
       = L_{fn} + \lambda\, g\, E_{quad},
\qquad \lambda = 3,\; g = 1.066\;}
$$

This is the same loss as the existing `--jac-norm rms_column --sobolev-lambda 3.2`.

**Why it wins:**

- **The derivative term is exactly the scored metric** ($E_{quad}$ on the batch). No column is starved, and the squares push hardest on the worst column.
- **Raw units ignore $h$ and $z$:** the weights $w_i$ in §3.
- **Log-sum balances the wrong quantity:** it pushes the easy $n_s$ and $A_s$ columns hardest.
- **Only one knob is left.** Once the column weights match the target, $\lambda$ alone trades $P(k)$ against gradient accuracy. Its plateau is $\lambda \in [3, 10]$.

**Measured at $N = 10$k (3 seeds), relative to the current loss:**

| median $\lvert\Delta P/P\rvert$ | max | $\partial\omega_b$ | $\partial\omega_{cdm}$ | $\partial h$ | $\partial n_s$ | $\partial \ln A_s$ | $\partial z$ | $E_{quad}$ |
|---|---|---|---|---|---|---|---|---|
| 0.41× | 0.66× | 0.97× | 0.98× | 0.15× | 0.52× | 0.56× | 0.16× | 0.32× |
