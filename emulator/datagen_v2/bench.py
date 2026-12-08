#!/usr/bin/env python3
"""
GPU benchmarks for the datagen_v2 analysis. Every variant is timed as
(first call incl. compile, best steady-state call) on the same batch of test-set
cosmologies and checked against the stored production data.

  python bench.py profile --batch 32     # spectra variants, step-count table, per-step cost split
  python bench.py jac --batch 32         # value+Jacobian variants (V7 vs custom_linear_solve)
"""

import argparse
import json
import os

import numpy as np
import jax
import jax.numpy as jnp
import diffrax as drx

import common as C
from common import Rodas5Flex

OUT = os.path.join(C.HERE, "results")
os.makedirs(OUT, exist_ok=True)


def rel(a, b):
    return np.abs(np.asarray(a) / np.asarray(b) - 1.0)


def report(name, first, steady, B, extra=""):
    print(f"{name:34s} first {first:8.1f} s   steady {steady:8.2f} s   "
          f"{B / steady:7.3f} cosmo/s  {extra}", flush=True)


# ── profile ───────────────────────────────────────────────────────────────────

def run_profile(args):
    B = args.batch
    theta, k_h, P_ref, _ = C.load_test(3 * B)
    k = jnp.asarray(k_h)
    res = {}

    # (a) production path: utils.compute_matter_power_batched (DirectAdjoint)
    import utils
    f_prod = lambda th: utils._batched_impl(th, k)[0]
    first, steady, Pk = C.timeit(f_prod, jnp.asarray(theta[:B]))
    report("spectra production (DirectAdj)", first, steady, B,
           f"max|dP/P| vs stored {rel(Pk, P_ref[:B]).max():.1e}")
    res["spectra_production"] = dict(first=first, steady=steady)

    # (b) same solver, ForwardMode (plain lax.while_loop), with step counts
    def spec(mode):
        s = Rodas5Flex(mode=mode)
        return jax.jit(jax.vmap(lambda th: C.logpk_steps(th, k, s), in_axes=0))

    f_lu = spec("lu")
    first, steady, (lp, ns) = C.timeit(f_lu, jnp.asarray(theta[:B]))
    d_lu = rel(10 ** np.asarray(lp), P_ref[:B])
    report("spectra Rodas5 lu + ForwardMode", first, steady, B,
           f"max|dP/P| vs stored {d_lu.max():.1e}  median {np.median(d_lu):.1e}")
    res["spectra_fwd_lu"] = dict(first=first, steady=steady, maxrel=float(d_lu.max()))
    steps = [np.asarray(ns)]
    for i in (1, 2):
        _, ns_i = f_lu(jnp.asarray(theta[i * B:(i + 1) * B]))
        steps.append(np.asarray(ns_i))
    steps = np.concatenate(steps)
    np.savez(os.path.join(OUT, "step_table.npz"), steps=steps, theta=theta[:3 * B], k_h=k_h)
    print(f"step table: {steps.shape}, mean {steps.mean():.1f}, max {steps.max()}, "
          f"lockstep efficiency per batch "
          f"{[round(float(steps[i*B:(i+1)*B].mean() / steps[i*B:(i+1)*B].max()), 3) for i in range(3)]}",
          flush=True)

    # (c) explicit-inverse stage solves (primal only)
    f_inv = spec("inv_cls")
    first, steady, (lp_inv, ns_inv) = C.timeit(f_inv, jnp.asarray(theta[:B]))
    d_inv = rel(10 ** np.asarray(lp_inv), 10 ** np.asarray(lp))
    report("spectra Rodas5 inverse + ForwardMode", first, steady, B,
           f"max|dP/P| vs lu {d_inv.max():.1e}  steps changed {(np.asarray(ns_inv) != np.asarray(ns)).mean():.2%}")
    res["spectra_fwd_inv"] = dict(first=first, steady=steady, maxrel_vs_lu=float(d_inv.max()))

    # (d) background only
    f_bg = jax.jit(jax.vmap(C.build_param))
    first, steady, _ = C.timeit(f_bg, jnp.asarray(theta[:B]))
    report("background only (vmap build_param)", first, steady, B)
    res["background"] = dict(first=first, steady=steady)

    # (e) per-step cost split at production lane count (B x Nk lanes)
    params = f_bg(jnp.asarray(theta[:B]))
    kmodes = jnp.asarray(theta[:B, 2])[:, None] * k[None, :]
    from prototype_fast_jacobians import (model_synchronous, adiabatic_ics_one_mode,
                                          determine_starting_time)

    def vf(t, y, p, km):
        return model_synchronous(tau=t, y=y, param=p, kmode=km, lmaxg=C.LMAXG,
                                 lmaxgp=C.LMAXGP, lmaxr=C.LMAXR, lmaxnu=C.LMAXNU,
                                 nqmax=C.NQMAX)

    def lanes(fn):  # vmap over cosmologies (param batched) and k (param shared)
        return jax.jit(jax.vmap(jax.vmap(fn, in_axes=(0, 0, None, 0)), in_axes=(0, 0, 0, 0)))

    def ics(p, km):
        t = determine_starting_time(param=p, k=km)
        y = adiabatic_ics_one_mode(tau=t, param=p, kmode=km, nvar=C.NVAR, lmaxg=C.LMAXG,
                                   lmaxgp=C.LMAXGP, lmaxr=C.LMAXR, lmaxnu=C.LMAXNU,
                                   nqmax=C.NQMAX)
        return t * 50.0, y  # a mid-history time; cost does not depend on the values
    t_l, y_l = jax.jit(jax.vmap(jax.vmap(ics, in_axes=(None, 0)), in_axes=(0, 0)))(params, kmodes)
    dt_l = 0.01 * t_l

    W_l = lanes(lambda t, y, p, km: jnp.eye(C.NVAR) / (0.25 * 0.01 * t)
                - jax.jacfwd(lambda yy: vf(t, yy, p, km))(y))(t_l, y_l, params, kmodes)
    LUp = jax.jit(jax.vmap(jax.vmap(jax.scipy.linalg.lu_factor)))(W_l)
    jax.block_until_ready(LUp)

    comps = {
        "vf (1 RHS eval)": lanes(lambda t, y, p, km: vf(t, y, p, km)),
        "J = jacfwd(vf) (81 jvps)": lanes(lambda t, y, p, km: jax.jacfwd(lambda yy: vf(t, yy, p, km))(y)),
        "jvp of vf (J x)": lanes(lambda t, y, p, km: jax.jvp(lambda yy: vf(t, yy, p, km), (y,), (y,))[1]),
    }
    timings = {}
    for name, fn in comps.items():
        _, s, _ = C.timeit(fn, t_l, y_l, params, kmodes, n=3)
        timings[name] = s
    f_lu_fac = jax.jit(jax.vmap(jax.vmap(jax.scipy.linalg.lu_factor)))
    _, timings["lu_factor"], _ = C.timeit(f_lu_fac, W_l, n=3)

    def chain_solve(lu, piv, y):
        for _ in range(8):
            y = jax.scipy.linalg.lu_solve((lu, piv), y)
        return y
    f_s8 = jax.jit(jax.vmap(jax.vmap(chain_solve)))
    _, timings["8x lu_solve"], _ = C.timeit(f_s8, LUp[0], LUp[1], y_l, n=3)
    f_inv = jax.jit(jax.vmap(jax.vmap(
        lambda lu, piv: jax.scipy.linalg.lu_solve((lu, piv), jnp.eye(C.NVAR)))))
    _, timings["inverse from LU"], Winv = C.timeit(f_inv, LUp[0], LUp[1], n=3)

    def chain_mv(Wi, y):
        for _ in range(8):
            y = Wi @ y
        return y
    f_mv8 = jax.jit(jax.vmap(jax.vmap(chain_mv)))
    _, timings["8x matvec (inverse)"], _ = C.timeit(f_mv8, Winv, y_l, n=3)

    term = drx.ODETerm(lambda t, y, a: vf(t, y, a[0], a[1]))

    def one_step(mode):
        s = Rodas5Flex(mode=mode)
        return lanes(lambda t, y, p, km: s.step(term, t, t + 0.01 * t, y, (p, km), None, False)[0])
    for mode in ("lu", "inv_cls"):
        _, timings[f"full Rodas5 step ({mode})"], _ = C.timeit(one_step(mode), t_l, y_l, params,
                                                              kmodes, n=3)
    print(f"\nper-step cost split, {B} x {k.shape[0]} = {B * k.shape[0]} lanes (ms):")
    for name, s in timings.items():
        print(f"  {name:28s} {1e3 * s:9.2f}")
    res["step_components_ms"] = {k_: 1e3 * v for k_, v in timings.items()}
    res["lanes"] = int(B * k.shape[0])
    res["batch"] = B
    with open(os.path.join(OUT, f"profile_b{B}.json"), "w") as f:
        json.dump(res, f, indent=1)


# ── jac ───────────────────────────────────────────────────────────────────────

def run_jac(args):
    B = args.batch
    theta, k_h, P_ref, J_ref = C.load_test(B)
    k = jnp.asarray(k_h)
    th = jnp.asarray(theta)
    res = {}
    col_scale = np.sqrt(np.mean(J_ref ** 2, axis=(0, 1)))

    def jstats(J):
        d = np.abs(np.asarray(J) - J_ref) / col_scale
        return np.median(d, axis=(0, 1)), d.max(axis=(0, 1))

    variants = args.variants.split(",")
    if "v7" in variants:
        from prototype_fast_jacobians import make_jac_3lane, Rodas5TransformedSharedLU
        f = jax.jit(jax.vmap(make_jac_3lane(Rodas5TransformedSharedLU(), drx.ForwardMode(),
                                            C.MAX_STEPS, C.RTOL, C.ATOL), in_axes=(0, None)))
        first, steady, J = C.timeit(lambda t: f(t, k), th)
        med, mx = jstats(J)
        report("V7 (SharedLU refinement), J only", first, steady, B,
               f"J vs stored: median {med.max():.1e} max {mx.max():.1e} (col-scale units)")
        res["v7"] = dict(first=first, steady=steady, med=med.tolist(), max=mx.tolist())
    for mode in ("lu_cls", "inv_cls"):
        if mode not in variants:
            continue
        s = Rodas5Flex(mode=mode)
        f = jax.jit(jax.vmap(lambda t: C.value_and_jac(t, k, s)))
        first, steady, (lp, J, ns) = C.timeit(f, th)
        med, mx = jstats(J)
        dP = rel(10 ** np.asarray(lp), P_ref)
        report(f"V8 {mode}: P(k) + J in one pass", first, steady, B,
               f"P vs stored max {dP.max():.1e}; J median {med.max():.1e} max {mx.max():.1e}")
        res[mode] = dict(first=first, steady=steady, med=med.tolist(), max=mx.tolist(),
                         p_maxrel=float(dP.max()))
    with open(os.path.join(OUT, f"jac_b{B}_{args.variants.replace(',', '_')}.json"), "w") as fo:
        json.dump(res, fo, indent=1)


# ── sorted-lane engine ────────────────────────────────────────────────────────

def run_sorted(args):
    import engine
    B = args.batch
    theta, k_h, P_ref, J_ref = C.load_test(2 * B)
    col_scale = np.sqrt(np.mean(J_ref ** 2, axis=(0, 1)))
    res = {}
    for L in [int(x) for x in args.lanes.split(",")]:
        if "spec" in args.variants:
            f = engine.make_spectra(k_h, L, mode=args.mode)
            cf = engine.default_coef(k_h)
            first, _, _ = C.timeit(f, jnp.asarray(theta[:B]), cf, n=0)
            _, steady, (lp, st) = C.timeit(f, jnp.asarray(theta[B:2 * B]), cf, n=1)
            st = np.asarray(st)
            d = rel(10 ** np.asarray(lp), P_ref[B:2 * B])
            report(f"sorted spectra L={L} ({args.mode})", first, steady, B,
                   f"max|dP/P| vs stored {d.max():.1e}; useful lane-steps {st.sum():.3g}")
            res[f"spec_L{L}"] = dict(first=first, steady=steady, maxrel=float(d.max()),
                                     lane_steps=float(st.sum()))
        if "jac" in args.variants:
            f = engine.make_value_and_jac(k_h, L, mode=args.jmode)
            cf = engine.default_coef(k_h)
            first, _, _ = C.timeit(f, jnp.asarray(theta[:B]), cf, n=0)
            _, steady, (lp, J, st) = C.timeit(f, jnp.asarray(theta[B:2 * B]), cf, n=1)
            d = rel(10 ** np.asarray(lp), P_ref[B:2 * B])
            dj = np.abs(np.asarray(J) - J_ref[B:2 * B]) / col_scale
            report(f"sorted P+J L={L} ({args.jmode})", first, steady, B,
                   f"P max {d.max():.1e}; J median {np.median(dj, axis=(0, 1)).max():.1e} "
                   f"max {dj.max(axis=(0, 1)).max():.1e}")
            res[f"jac_L{L}"] = dict(first=first, steady=steady, p_maxrel=float(d.max()),
                                    j_med=np.median(dj, axis=(0, 1)).tolist(),
                                    j_max=dj.max(axis=(0, 1)).tolist())
    tag = f"sorted_b{B}_{args.variants.replace(',', '_')}_{args.lanes.replace(',', '_')}"
    with open(os.path.join(OUT, tag + ".json"), "w") as fo:
        json.dump(res, fo, indent=1)


def run_check(args):
    """Exactness: sorted-lane engine vs the unsorted lockstep solve, same GPU, same lanes."""
    import engine
    B = args.batch
    theta, k_h, _, _ = C.load_test(B)
    k = jnp.asarray(k_h)
    th = jnp.asarray(theta)
    s = Rodas5Flex(mode="lu")
    f_ref = jax.jit(jax.vmap(lambda t: C.logpk_steps(t, k, s)))
    lp_ref, st_ref = [np.asarray(x) for x in f_ref(th)]
    for L in [int(x) for x in args.lanes.split(",")]:
        f = engine.make_spectra(k_h, L)
        lp, st = [np.asarray(x) for x in f(th, engine.default_coef(k_h))]
        same = lp == lp_ref
        d = np.abs(10 ** (lp - lp_ref) - 1)
        print(f"L={L}: bit-identical lanes {same.mean():.2%}; same step count "
              f"{(st == st_ref).mean():.2%}; |dP/P| median {np.median(d):.1e} "
              f"p99 {np.percentile(d, 99):.1e} max {d.max():.1e}", flush=True)
        # how often do two *identical* reference runs differ? (run-to-run noise floor)
    lp2 = np.asarray(f_ref(th)[0])
    print(f"reference vs itself (rerun): bit-identical {np.mean(lp2 == lp_ref):.2%}", flush=True)


def run_prodref(args):
    """Production pipeline (utils._batched_impl, B=32 lockstep) on the first N test
    cosmologies, saved as the same-machine reference for validation."""
    import utils
    theta, k_h, _, _ = C.load_test(args.batch)
    k = jnp.asarray(k_h)
    Ps, t = [], 0.0
    import time
    for s in range(0, len(theta), 32):
        t0 = time.time()
        Ps.append(np.asarray(utils._batched_impl(jnp.asarray(theta[s:s + 32]), k)[0]))
        t += time.time() - t0 if s else 0.0
    np.savez(os.path.join(OUT, f"prod_sol_{len(theta)}.npz"), power_spectra=np.concatenate(Ps),
             cosmo_params_samples=theta, k_modes=k_h, steady_seconds=t,
             steady_batches=len(Ps) - 1)
    print(f"production reference: {len(theta)} cosmologies, steady {t:.1f} s for "
          f"{len(Ps) - 1} batches of 32 -> {32 * (len(Ps) - 1) / t:.3f} cosmo/s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["profile", "jac", "sorted", "check", "prodref"])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--variants", default="v7,lu_cls,inv_cls")
    p.add_argument("--lanes", default="8192", help="sorted: lanes per chunk (comma list)")
    p.add_argument("--mode", default="lu", help="sorted spectra: Rodas5Flex mode")
    p.add_argument("--jmode", default="lu_cls", help="sorted P+J: Rodas5Flex mode")
    a = p.parse_args()
    print("devices:", jax.devices(), flush=True)
    {"profile": run_profile, "jac": run_jac, "sorted": run_sorted, "check": run_check, "prodref": run_prodref}[a.what](a)
