# Augmented Sensitivity ODE: Making Jacobian Generation ~5× Faster

## The Problem With the Current Approach

Generating `∂log₁₀P(k)/∂θ` currently uses:

```python
_jac_single = jax.jacfwd(_log_pk_impl, argnums=0)
batched_jac = jax.jit(jax.vmap(_jac_single, in_axes=(0, None)))
```

`jax.jacfwd` is implemented internally as `vmap(jvp)` over the 6 standard basis
vectors of the parameter space. A `jvp` call runs the full **augmented** ODE:

```
primal:   dy/dt = f(y, t, θ)          integrated from t_ini → t_out
tangent:  dδy/dt = (∂f/∂y)·δy + ...  one tangent direction per call
```

So for one cosmology, the current approach runs **7 independent ODE integrations**:
one primal + six tangent solves, one per parameter
(ωb, ωcdm, h, ns, ln10¹⁰As, z).

The Boltzmann hierarchy at the default truncation (lmax=11, nqmax=3) has
**n = 91 ODE variables per k-mode**. At each step of the Rosenbrock (Rodas5)
solver, the critical operation is factorising the matrix:

```
A = I/(h·γ) − J_y      where J_y = ∂f/∂y  (91×91 per k-mode)
```

**This LU factorisation costs O(n³) = O(91³) ≈ 750k operations**, and it is
repeated independently for each of the 6 tangent solves. The total LU cost per
Rosenbrock step is therefore ~7 × 750k = **5.3M operations**, even though J_y
is identical across all six tangent directions.

---

## The Fix: Augmented Sensitivity Equations

Instead of solving 6 separate tangent ODEs, pack all 6 sensitivity directions
into one augmented state and solve once:

```
augmented state z = [y | S₁ | S₂ | S₃ | S₄ | S₅ | S₆]
                      91   91   91   91   91   91   91   = 637 variables
```

where `Sᵢ = ∂y/∂θᵢ` is the i-th sensitivity vector. The augmented RHS is:

```
dy/dt  = f(y, t, θ)                                  (primal, same as before)
dSᵢ/dt = (∂f/∂y) · Sᵢ  +  ∂f/∂θᵢ     i = 1…6     (variational equations)
```

Initial conditions: `y(t₀) = y₀(θ)`,  `Sᵢ(t₀) = ∂y₀/∂θᵢ`  (or zero if the
initial conditions don't depend on θᵢ).

### Why the Jacobian of the Augmented System is Block Lower-Triangular

The Jacobian of the augmented RHS with respect to the augmented state is:

```
                y    S₁   S₂   …   S₆
          y  [J_y    0    0   …    0  ]
         S₁  [Q₁    J_y  0   …    0  ]
         S₂  [Q₂    0   J_y  …    0  ]
          ⋮  [ ⋮                   ⋮  ]
         S₆  [Q₆    0    0   …   J_y ]
```

where `Qᵢ = ∂(J_y·Sᵢ)/∂y` involves second derivatives of `f` (the Hessian
contracted with Sᵢ).

**Key insight:** the diagonal blocks are all the same matrix J_y.

For the Rosenbrock stage matrix `A = I/(h·γ) − J_aug`, the block structure
becomes:

```
A = [(I/hγ − J_y)     0           0     …  ]
    [  −Q₁           (I/hγ − J_y)  0    …  ]
    [  −Q₂             0          (I/hγ−J_y)…]
```

---

## The "Decoupled Direct Method": Dropping the Off-Diagonal Coupling

The blocks Qᵢ contain second derivatives of f. In practice these are:
1. Expensive to compute
2. Small compared to the diagonal (J_y dominates)

The standard numerical trick — used widely in ODE sensitivity software (DASPK,
CVODES, etc.) — is to **drop Qᵢ** and treat the blocks as independent. This is
called the **decoupled direct method**. The stage matrix becomes:

```
A ≈ block-diag(I/hγ − J_y,  I/hγ − J_y,  …)   (7 identical diagonal blocks)
```

LU-factorising this block-diagonal system costs:
- **1 LU factorisation** of (n × n): O(n³) = O(91³) ≈ 750k ops  
- **7 forward/back substitutions** using that factorisation: O(7·n²) ≈ 57k ops

Compare to the current approach:
- **7 LU factorisations**: O(7·n³) ≈ 5.3M ops  
- **7 forward/back substitutions**: O(7·n²) ≈ 57k ops

**Speedup in the LU step: ~7×.**

The LU factorisation dominates for stiff systems (n=91 means LU is ~n/7 = 13×
more expensive than one solve). Overall speedup in Jacobian generation:
if LU accounts for ~60–70% of integration time, total speedup is **3–5×**.

This matches the theoretical budget: 10k Jacobians currently takes ~20 GPU-hours;
augmented sensitivity could bring it down to **4–7 GPU-hours**.

---

## Implementation Sketch in Diffrax / perturbations.py

The change is self-contained to `perturbations.py`. The rough approach:

### Step 1 — Augment the RHS

```python
def model_synchronous_with_sensitivity(
        *, tau, y_aug, param, kmode, lmaxg, lmaxgp, lmaxr, lmaxnu, nqmax):
    n = n_state   # 91 for default settings
    y  = y_aug[:n]                    # primal state
    S  = y_aug[n:].reshape(n, 6)      # sensitivity matrix (n×6)

    # --- primal RHS (unchanged) ---
    dy = model_synchronous_rhs(tau=tau, y=y, param=param, kmode=kmode, ...)

    # --- J_y · S  (matrix-vector products, shared Jacobian) ---
    # Use jax.jvp to compute J_y @ each column of S without materialising J_y:
    def jvp_col(v):
        _, jv = jax.jvp(lambda y_: model_synchronous_rhs(y=y_, ...), (y,), (v,))
        return jv
    JyS = jax.vmap(jvp_col, in_axes=1, out_axes=1)(S)   # (n, 6)

    # --- ∂f/∂θ  (parameter Jacobian, one column per parameter) ---
    Jtheta = jax.jacobian(
        lambda p: model_synchronous_rhs(param=p, y=y, ...), argnums=0
    )(param)    # (n, 6)

    dS = JyS + Jtheta    # (n, 6)

    return jnp.concatenate([dy, dS.ravel()])
```

### Step 2 — Set augmented initial conditions

```python
y_aug_0 = jnp.concatenate([y_0, jnp.zeros(n * 6)])
```

(Sensitivity starts at zero if the initial conditions y₀ don't depend on θ,
which is approximately true for the tight-coupling initial conditions used in
DISCO-EB.)

### Step 3 — Solve once, extract Jacobian

```python
sol = diffeqsolve(..., y0=y_aug_0, ...)
y_aug_out = sol.ys[0]          # at requested a_out
y_out = y_aug_out[:n]
S_out = y_aug_out[n:].reshape(n, 6)   # ∂y/∂θ at a_out

# Apply chain rule: ∂P(k)/∂θ = ∂P/∂y · S
Pk, dPk_dtheta = get_power_and_sensitivity(y_out, S_out, ...)
```

---

## Important Caveats

1. **Decoupled approximation introduces small errors.** Dropping Qᵢ (the
   Hessian coupling) makes the Rosenbrock stages slightly inconsistent with the
   true variational equations. In practice the error is O(h²) per step and
   negligible for the step sizes Rodas5 chooses, but it should be validated by
   comparing against the current `jacfwd` output on a test set.

2. **The Rosenbrock Jacobian used inside the solver is already J_y.** Rodas5
   in Diffrax already computes and factors J_y at each step. Ideally, we'd
   reuse that factorisation for the sensitivity blocks rather than recomputing
   it via `jax.jvp`. Accessing the solver's internal factorisation requires
   hooking into Diffrax at a lower level than the public API — possible but
   more invasive.

3. **Memory cost scales linearly.** Augmented state is 7× larger per k-mode.
   For vmap over k-modes × batch of 8 cosmologies, GPU memory usage increases
   proportionally. With 420 k-modes, 8 cosmologies, 91 state variables:
   current = 420 × 8 × 91 × 8 bytes ≈ 2.4 MB → augmented ≈ 17 MB. Fine.

4. **Initial conditions sensitivity.** If the initial perturbation amplitudes
   (set in `ics_adiabatic` or similar) depend on θ (e.g., through As or the
   background), the augmented initial condition needs ∂y₀/∂θ ≠ 0 for those
   parameters. This is a one-time computation (∂y₀/∂θ is just a vector, not an
   ODE) and can be handled with a single `jax.jacobian` call at t=t₀.

---

## Effect on Accuracy and P(k) Speed

### Accuracy of the Jacobians

Dropping Qᵢ only affects how the Rosenbrock stages are computed for the
sensitivity variables Sᵢ — it does **not** touch the primal ODE for y. The
primal solution y(t) and therefore P(k) are bit-for-bit identical to the
current implementation. The Jacobians Sᵢ = ∂y/∂θᵢ carry an approximation
error of O(h²) per step from the missing Hessian coupling, but at
rtol=atol=1e-4 this is far below the ~0.1% Jacobian accuracy required for
Sobolev training. The right validation step is to compare augmented-sensitivity
Jacobians against current `jacfwd` Jacobians on a small test batch and confirm
the discrepancy is negligible.

If zero approximation is required — Jacobians exactly matching `jacfwd` — keep
the Qᵢ terms. The augmented Jacobian is then no longer block-diagonal, so
LU-sharing is lost, but you still benefit from solving one ODE instead of 7
(the primal trajectory is computed once). That alone gives a smaller but
genuine speedup.

### Effect on P(k)-only generation speed

None. The augmented state is 7× larger (91 → 637 variables per k-mode), but
this cost is only paid when computing Jacobians. The natural implementation
keeps two separate code paths:

- `generate_training_data.py` calls the existing `evolve_perturbations` with
  the 91-variable state — **completely unchanged, same speed**
- `generate_jacobians.py` calls a new `evolve_perturbations_with_sensitivity`
  with the 637-variable augmented state

P(k)-only generation is unaffected.

---

## Summary

| Approach | ODE solves per cosmology | LU factorisations per step |
|---|---|---|
| Current (`jacfwd`) | 7 (1 primal + 6 tangents) | 7 × O(n³) |
| Augmented sensitivity | 1 (single augmented system) | 1 × O(n³) + 7 × O(n²) |
| **Expected speedup** | — | **~3–5× overall** |

The change is entirely localised to `perturbations.py` (the augmented RHS) and
`generate_jacobians.py` (the post-processing to extract Sᵢ and convert to
∂log₁₀P/∂θᵢ). The emulator training pipeline and evaluation code are unaffected.
