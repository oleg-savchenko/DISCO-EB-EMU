# EB Data Generation JAX Analysis

This note addresses the current DISCO-EB matter power spectrum data-generation setup, where `compute_matter_power` runs `evolve_background`, then `evolve_perturbations` over 420 k-modes, and many cosmologies are processed using an outer `jax.vmap`.

## Main Correction

The mental model is close, but the statement that `vmap(jit(f))` re-traces the function on every call is not quite right.

`vmap(jit(f))` does not mean "compile scalar `f`, then launch it once per cosmology." JAX batches the jitted call. In a small check on this environment's JAX 0.5.0, `vmap(jit(f))` traced the Python body at the unmapped element shape once, but XLA still compiled separate batched executable variants for global shapes such as `(4, 3)` and `(5, 3)`.

So the important distinction is:

```python
vmap(jit(f))
```

usually gives a batched compiled computation, with cache entries specialized to the batched input shapes.

```python
jit(vmap(f))
```

is the cleaner production spelling: one explicit batched jitted function, one obvious cache boundary, and usually less Python/transformation overhead around each call.

Relevant JAX docs:

- JIT compilation and caching: https://docs.jax.dev/en/latest/jit-compilation.html
- `jax.jit`: https://docs.jax.dev/en/latest/_autosummary/jax.jit.html
- `jax.vmap`: https://docs.jax.dev/en/latest/_autosummary/jax.vmap.html

## 1. `vmap(jit(f))` vs `jit(vmap(f))`

For repeated fixed-shape batches, both forms can end up with very similar compiled work. Still, `jit(vmap(f))` is the recommended structure here because the compilation boundary matches the unit of work you actually run: one batch of cosmologies.

Recommended structure:

```python
def _compute_matter_power_impl(cosmo_params, kmodes_in_Mpc_h):
    ...

compute_matter_power = jax.jit(_compute_matter_power_impl)

compute_matter_power_batched = jax.jit(
    jax.vmap(_compute_matter_power_impl, in_axes=(0, None))
)
```

Then benchmark with synchronization:

```python
Pk_batch, _ = compute_matter_power_batched(params_batch, k_modes)
Pk_batch.block_until_ready()
```

JAX dispatch is asynchronous, so timing without `.block_until_ready()` can measure enqueue time rather than actual device runtime.

Asynchronous dispatch docs:

- https://docs.jax.dev/en/latest/async_dispatch.html

## 2. Is The Single-Sample Warm-Up Useful?

Mostly no, not for the production batched calls.

The scalar call:

```python
compute_matter_power(cosmo_params_samples[0], k_modes)
```

primes a compiled executable for shapes roughly:

```text
(6,), (420,)
```

But the batched data-generation call compiles for shapes roughly:

```text
(batch_size, 6), (420,)
```

That is a different compiled executable. The scalar warm-up may be useful as a quick correctness/debug check, but it should not be expected to speed up the batched run.

The useful warm-up is the batched one:

```python
Pk_first, _ = compute_matter_power_batched(
    cosmo_params_samples[:batch_size],
    k_modes,
)
```

Keeping that result as batch 1, as the current script does, is good.

## 3. Last-Batch Shape Mismatch

If `num_samples` is not divisible by `batch_size`, the final batch has a different leading dimension, for example:

```text
(37, 6)
```

instead of:

```text
(500, 6)
```

With normal `jit`, JAX specializes compiled executables to input abstract shapes/dtypes. A short final batch can therefore trigger a separate trace/compile.

For long production runs, avoid that by padding the final batch to the fixed batch size, then slicing the result:

```python
last = cosmo_params_samples[start:end]
n_last = len(last)

if n_last < batch_size:
    n_pad = batch_size - n_last
    padded = np.concatenate([last, cosmo_params_samples[:n_pad]], axis=0)
else:
    padded = last

Pk_padded, _ = compute_matter_power_batched(padded, k_modes)
Pk_batch = Pk_padded[:n_last]
```

That keeps every production call at the same compiled shape.

## 4. Better JAX Primitives For This Pattern

`vmap` gives the most direct parallelism. It is the right first tool when memory allows it. The tradeoff is that all mapped lanes run in the same staged computation, so memory pressure can be high.

`jax.lax.map` can be useful as a memory/performance compromise. With `batch_size=...`, it maps over the leading axis in chunks and uses `vmap` inside each chunk. The JAX docs describe this as a memory-efficient version of `vmap` or a more performant version of elementwise `map`.

Docs:

- https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html

`jax.lax.scan` is useful for sequential iteration with a fixed number of steps and lower compile-time cost than an unrolled Python loop. It lowers to a single loop operation. It is not the main primitive to maximize parallelism over independent cosmologies on one A100, but it can help if you choose to stream batches through a larger compiled driver.

Docs:

- https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html

Double `vmap` is conceptually what the current computation already has: an outer `vmap` over cosmologies and an inner vectorization over k-modes inside `evolve_perturbations`. More vectorization axes are not automatically better. For stiff/adaptive ODE solves, memory and synchronization behavior can dominate.

## 5. Overall DISCO-EB Assessment

Outermost `vmap` over cosmologies is a reasonable strategy, but a very large cosmology batch size should not be assumed optimal.

Each batch represents roughly:

```text
batch_size * 420
```

stiff perturbation ODE solves, plus one background/thermodynamics solve per cosmology. For adaptive solvers, mapped lanes can have uneven work. The fastest lanes can effectively wait for the slowest lanes within the batched computation, and memory can become the limiting factor before arithmetic throughput is saturated.

Recommended production path:

1. Use `jit(vmap(_compute_matter_power_impl))` for the batched function.
2. Drop the scalar warm-up unless using it as a debug check.
3. Keep a batched warm-up and reuse its output as batch 1.
4. Pad the final batch to avoid a final shape-specific compilation.
5. Tune `batch_size` empirically on the A100. Try small powers of two first: `1, 2, 4, 8, 16, 32, 64`, and only then test larger values.
6. Time only synchronized computations using `.block_until_ready()`.
7. Consider enabling the persistent compilation cache for repeated SLURM runs if compile time is painful.

Persistent compilation cache docs:

- https://docs.jax.dev/en/latest/persistent_compilation_cache.html

## Repo-Specific Practical Note

The current venv can import `discoeb`, but it imports the installed `site-packages` copy, not the local checkout. The installed copy does not include the local `evolve_perturbations(..., kmodes=...)` signature change.

Before benchmarking or submitting the data-generation job, make the job use the local checkout, either with editable install:

```bash
cd /gpfs/home5/osavchenko/EB-DISCO-EMU
source /gpfs/home5/osavchenko/venvs/eb/bin/activate
python -m pip install -e .
```

or by setting:

```bash
export PYTHONPATH=/gpfs/home5/osavchenko/EB-DISCO-EMU/src:$PYTHONPATH
```

The editable install is cleaner for the SLURM workflow.
