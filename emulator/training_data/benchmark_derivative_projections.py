#!/usr/bin/env python3
"""
benchmark_derivative_projections.py — Full Jacobians/Hessians of log10 P(k)
through DISCO-EB vs their random projections (jvp-based), timed with the
compile run and warmed-up runs reported separately.

Why projections: a directional derivative J·v costs ONE forward-mode tangent
lane through the stiff ODE solve instead of 6 (full Jacobian), and a bilinear
Hessian projection v1ᵀH v2 costs ONE second-order lane instead of ~36 (full
Hessian). With v drawn fresh on the unit hypersphere, E[(J v) vᵀ]·n_params = J
and E[v1ᵀH v2] recovers H entries in expectation — so for *training losses*
(sketched Sobolev, Hutchinson-style curvature supervision) fresh draws per
step deliver the full-object gradient signal in expectation at the cost of a
few lanes per sample. The savings grow with parameter count (9-parameter
w0/wa/mnu extension: 9 lanes -> 1, ~81 -> 1).

Variants (theta in R^6, f(theta) = log10 P(k) in R^Nk; v1, v2 are ARGUMENTS
so fresh draws never retrigger compilation):

  primal      f(theta)                                     (Nk,)
  jac_full    jacfwd(f)                                    (Nk, 6)
  jac_proj    jvp(f; v1)                                   (Nk,)
  hess_full   jacfwd(jacfwd(f))                            (Nk, 6, 6)
  hess_hvp    jacfwd(theta -> jvp(f; v1))                  (Nk, 6)    H @ v1
  hess_proj   jvp(theta -> jvp(f; v1); v2)                 (Nk,)      v1ᵀ H v2

Pipeline: the standard production path (utils._compute_matter_power_impl,
Rodas5Transformed + DirectAdjoint), as validated for nested forward AD in
emulator/hessian_check.py.

Usage (GPU):
    python3 emulator/training_data/benchmark_derivative_projections.py
    sbatch emulator/training_data/gpu_job_benchmark_projections.sh --nk-sub 420
"""

import argparse
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import _compute_matter_power_impl

NP6 = 6
FIDUCIAL = jnp.array([0.02237, 0.1200, 0.6736, 0.9649, 3.044, 1.0])


def _log_pk(cosmo6, k_h):
    Pk, _ = _compute_matter_power_impl(cosmo6, k_h)
    return jnp.log10(Pk + 1e-30)


# ── Variant factory ───────────────────────────────────────────────────────────

def make_variants(k_h, batch, shared_lu=False):
    """Return {label: jitted fn(theta(s), v1, v2)}; v-arguments are ignored by
    the variants that do not use them (kept for a uniform timing harness).

    shared_lu=True routes the pipeline through the exact shared-LU solver
    (Rodas5TransformedSharedLU + ForwardMode from prototype_fast_jacobians).
    Only the FIRST-ORDER variants are built in that mode: the one-step
    refinement is exact for Jacobians, while exact second-order tangents would
    need the two-step refinement (see fast_jacobian_generation.md §3.3)."""

    if shared_lu:
        import diffrax as drx
        import prototype_fast_jacobians as pf

        def f(c):
            return pf.log_pk(c, k_h, solver=pf.Rodas5TransformedSharedLU(),
                             adjoint=drx.ForwardMode(),
                             max_steps=2048, rtol=1e-4, atol=1e-4)
    else:
        def f(c):
            return _log_pk(c, k_h)

    def jvp1(c, v):
        return jax.jvp(f, (c,), (v,))[1]

    single = {
        'primal':    lambda c, v1, v2: f(c),
        'jac_full':  lambda c, v1, v2: jax.jacfwd(f)(c),
        'jac_proj':  lambda c, v1, v2: jvp1(c, v1),
    }
    if not shared_lu:
        single.update({
            'hess_full': lambda c, v1, v2: jax.jacfwd(jax.jacfwd(f))(c),
            'hess_hvp':  lambda c, v1, v2: jax.jacfwd(lambda cc: jvp1(cc, v1))(c),
            'hess_proj': lambda c, v1, v2: jax.jvp(
                lambda cc: jvp1(cc, v1), (c,), (v2,))[1],
        })
    if batch > 1:
        return {name: jax.jit(jax.vmap(fn, in_axes=(0, None, None)))
                for name, fn in single.items()}
    return {name: jax.jit(lambda c, v1, v2, fn=fn: fn(c[0], v1, v2)[None])
            for name, fn in single.items()}


def unit_vector(key):
    v = jax.random.normal(key, (NP6,))
    return v / jnp.linalg.norm(v)


# ── Main ──────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Time full vs projected Jacobians/Hessians through DISCO-EB.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--nk-sub', type=int, default=60,
                   help='k-modes (uniform subsample of the 420 grid); '
                        'derivative cost is ~linear in this')
    p.add_argument('--batch', type=int, default=1,
                   help='vmap over a batch of jittered cosmologies')
    p.add_argument('--warm-runs', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_10k.npz',
                   help='source of the k-grid (k_modes)')
    p.add_argument('--shared-lu', action='store_true',
                   help='route through the exact shared-LU solver '
                        '(first-order variants only)')
    return p


def main():
    args = build_parser().parse_args()
    print(f"devices: {jax.devices()}")

    k_full = np.load(args.data)['k_modes']
    stride = max(1, len(k_full) // args.nk_sub)
    k_h = jnp.asarray(k_full[np.arange(0, len(k_full), stride)[:args.nk_sub]])
    print(f"Nk = {len(k_h)} (subsampled from {len(k_full)}), "
          f"batch = {args.batch}, warm runs = {args.warm_runs}, "
          f"n_params = {NP6}, solver = "
          f"{'shared-LU (first order only)' if args.shared_lu else 'standard'}")

    key = jax.random.PRNGKey(args.seed)
    if args.batch > 1:
        key, sk = jax.random.split(key)
        jitter = 1.0 + 0.02 * jax.random.normal(sk, (args.batch, NP6))
        cosmos = FIDUCIAL[None, :] * jitter
    else:
        cosmos = FIDUCIAL[None, :]

    variants = make_variants(k_h, args.batch, shared_lu=args.shared_lu)

    # ── timing ────────────────────────────────────────────────────────────────
    results = {}
    outputs = {}   # last warm output per variant, for the consistency checks
    vs_used = {}
    for name, fn in variants.items():
        key, k1, k2 = jax.random.split(key, 3)
        v1, v2 = unit_vector(k1), unit_vector(k2)

        t0 = time.time()
        out = fn(cosmos, v1, v2)
        jax.block_until_ready(out)
        first_call = time.time() - t0

        warm = []
        for _ in range(args.warm_runs):
            key, k1, k2 = jax.random.split(key, 3)
            v1, v2 = unit_vector(k1), unit_vector(k2)
            t0 = time.time()
            out = fn(cosmos, v1, v2)
            jax.block_until_ready(out)
            warm.append(time.time() - t0)
        warm = np.array(warm)

        results[name] = dict(first_call=first_call,
                             compile_pure=first_call - warm.mean(),
                             warm_mean=warm.mean(),
                             warm_min=warm.min(), warm_max=warm.max())
        outputs[name] = np.array(out)
        vs_used[name] = (np.array(v1), np.array(v2))
        print(f"  {name:>10s}: first call {first_call:8.2f}s  "
              f"(pure compile {first_call - warm.mean():8.2f}s)   "
              f"warm {warm.mean():7.3f}s  [{warm.min():.3f}, {warm.max():.3f}]",
              flush=True)

    # ── consistency checks (recompute full objects at the same v draws) ──────
    print("\nConsistency checks (|Δ| / RMS of reference):")
    v1j, _ = vs_used['jac_proj']
    J = np.array(variants['jac_full'](cosmos, jnp.zeros(NP6), jnp.zeros(NP6)))

    def relerr(a, b):
        return np.max(np.abs(a - b)) / (np.sqrt(np.mean(b**2)) + 1e-30)

    print(f"  jac_proj  vs J @ v1      : {relerr(outputs['jac_proj'], J @ v1j):.2e}")
    if 'hess_full' in variants:
        H = np.array(variants['hess_full'](cosmos, jnp.zeros(NP6), jnp.zeros(NP6)))
        v1h, _ = vs_used['hess_hvp']
        print(f"  hess_hvp  vs H @ v1      : {relerr(outputs['hess_hvp'], H @ v1h):.2e}")
        v1p, v2p = vs_used['hess_proj']
        print(f"  hess_proj vs v1ᵀ H v2    : "
              f"{relerr(outputs['hess_proj'], (H @ v1p) @ v2p):.2e}")

    # ── summary ───────────────────────────────────────────────────────────────
    tp = results['primal']['warm_mean']
    print("\nSummary (warm-run costs):")
    print(f"{'variant':>10} {'warm [s]':>10} {'x primal':>9} {'lanes(est)':>11}")
    for name, r in results.items():
        lanes = (r['warm_mean'] - tp) / max((results['jac_proj']['warm_mean'] - tp), 1e-9)
        print(f"{name:>10} {r['warm_mean']:>10.3f} {r['warm_mean']/tp:>9.2f} "
              f"{lanes:>11.1f}")

    mJ = results['jac_full']['warm_mean'] / results['jac_proj']['warm_mean']
    print(f"\nBreak-even draw counts (warm): "
          f"jac_proj m* = {mJ:.1f}  (full J = {NP6} lanes)")
    if 'hess_full' in results:
        mH = results['hess_full']['warm_mean'] / results['hess_proj']['warm_mean']
        mHv = results['hess_full']['warm_mean'] / results['hess_hvp']['warm_mean']
        print(f"                               "
              f"hess_proj m* = {mH:.1f}  hess_hvp m* = {mHv:.1f}  "
              f"(full H = {NP6*(NP6+1)//2} unique entries)")
    print("\nReading: m random draws cost m x t_proj; below m* they are cheaper "
          "per sample than the full object. For training losses the draws are "
          "unbiased (E[n·(Jv)vᵀ] = J), so fresh v per step supplies the full "
          "gradient signal in expectation — the relevant comparison is then "
          "t_proj per step vs t_full per step, i.e. the ratios above.")


if __name__ == '__main__':
    main()
