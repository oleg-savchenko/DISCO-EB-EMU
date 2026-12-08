"""
Shared runner for generate_spectra.py and generate_spectra_jacobians.py.

Pipeline per pool of `--pool` cosmologies (one jit call, compiled once):
  1. background + Recfast for the pool (vmap),
  2. all pool x Nk modes solved as independent lanes, sorted by a learned step-count
     predictor and cut into chunks of `--lanes` lanes, each chunk one vmapped while_loop
     (lax.map over chunks), so lanes of similar length share a loop,
  3. log10 P(k) (and, with jacobians, the 3 ODE Jacobian columns by forward mode with
     custom_linear_solve tangents + analytic n_s / ln10^10 A_s / z columns, same pass).

Physics and numerics are the production ones (Rodas5, rtol=atol=1e-4, lmax=11, nqmax=3,
max_steps=2048, float64). Reordering lanes never changes a lane's result.

Output .npz (same keys as the existing datasets, plus bookkeeping):
  cosmo_params_samples (N,6), k_modes (Nk,), power_spectra (N,Nk) [(Mpc/h)^3],
  dlogPk_dtheta (N,Nk,6) [jacobians only], steps (N,Nk) attempted solver steps,
  pool_seconds (n_pools,) steady GPU wall time per pool, compile_seconds, config (json).
"""

import argparse
import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

import common as C
import engine


def build_parser(desc, default_out):
    p = argparse.ArgumentParser(description=desc)
    src = p.add_argument_group("cosmologies")
    src.add_argument("--params-from", default=None, metavar="NPZ",
                     help="take cosmo_params_samples (and k_modes) from this file, e.g. the "
                          "spectra file, so both training sets share cosmologies")
    src.add_argument("--num-samples", type=int, default=10_000)
    src.add_argument("--seed", type=int, default=42)
    src.add_argument("--start", type=int, default=0, help="first sample index (slicing)")
    src.add_argument("--count", type=int, default=None, help="number of samples (slicing)")
    src.add_argument("--k-min", type=float, default=1e-5)
    src.add_argument("--k-max", type=float, default=10.0)
    src.add_argument("--num-k", type=int, default=420)
    run = p.add_argument_group("execution")
    run.add_argument("--pool", type=int, default=512, help="cosmologies per jit call")
    run.add_argument("--lanes", type=int, default=None,
                     help="lanes per while_loop chunk [default: 6144 spectra, 4096 with Jacobians]")
    run.add_argument("--max-pools", type=int, default=None,
                     help="stop after this many pools (benchmarking)")
    run.add_argument("--no-refit", dest="refit", action="store_false",
                     help="keep the stored step predictor instead of refitting it online")
    p.add_argument("--output", default=default_out)
    return p


def _features_np(theta):
    z, h, oc, ob = theta[:, 5], theta[:, 2], theta[:, 1], theta[:, 0]
    return np.stack([np.ones_like(z), z, z ** 2, np.log1p(z), h, oc, ob], axis=1)


def _refit(theta, steps):
    coef, *_ = np.linalg.lstsq(_features_np(theta), np.log(np.maximum(steps, 1)), rcond=None)
    return coef


def _cosmologies(args):
    if args.params_from:
        d = np.load(args.params_from)
        theta, k_h = d["cosmo_params_samples"], d["k_modes"]
    else:
        import utils
        theta = utils.generate_lhs_samples(args.num_samples, utils.DEFAULT_BOUNDS, seed=args.seed)
        k_h = np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.num_k)
    end = len(theta) if args.count is None else min(len(theta), args.start + args.count)
    return theta[args.start:end], k_h


def run(args, with_jacobians):
    theta, k_h = _cosmologies(args)
    if args.lanes is None:
        args.lanes = 4096 if with_jacobians else 6144
    N, Nk, P = len(theta), len(k_h), args.pool
    n_pools = int(np.ceil(N / P))
    if args.max_pools:
        n_pools = min(n_pools, args.max_pools)
    print(f"{N} cosmologies x {Nk} k | pool {P} | lanes/chunk {args.lanes} | "
          f"{'P(k) + Jacobians' if with_jacobians else 'P(k) only'} | {n_pools} pools",
          flush=True)

    make = engine.make_value_and_jac if with_jacobians else engine.make_spectra
    fn = make(k_h, args.lanes)
    coef = engine.default_coef(k_h)
    if coef is None:  # no stored predictor for this grid: unsorted first pool, then refit
        coef = jnp.zeros((7, Nk))
    coef = jnp.asarray(coef)

    def pool_theta(i):
        idx = np.arange(i * P, (i + 1) * P)
        idx = np.where(idx < N, idx, idx % max(N, 1))   # pad the last pool by repeats
        return jnp.asarray(theta[idx]), min(P, N - i * P)

    t0 = time.time()
    compiled = jax.jit(fn).lower(pool_theta(0)[0], coef).compile()
    compile_s = time.time() - t0
    print(f"compile {compile_s:.1f} s", flush=True)

    # resume
    done, out = 0, {"logp": [], "jac": [], "steps": [], "pool_seconds": []}
    if os.path.exists(args.output):
        prev = np.load(args.output, allow_pickle=True)
        done = int(prev["n_done"])
        out["logp"] = [np.log10(prev["power_spectra"])]
        out["steps"] = [prev["steps"]]
        out["pool_seconds"] = list(prev["pool_seconds"])
        if with_jacobians:
            out["jac"] = [prev["dlogPk_dtheta"]]
        print(f"resuming after {done} cosmologies", flush=True)
    first_pool = done // P

    for i in range(first_pool, n_pools):
        th, n_real = pool_theta(i)
        t0 = time.time()
        res = jax.block_until_ready(compiled(th, coef))
        dt = time.time() - t0
        logp, steps = np.asarray(res[0])[:n_real], np.asarray(res[-1])[:n_real]
        out["logp"].append(logp)
        out["steps"].append(steps)
        if with_jacobians:
            out["jac"].append(np.asarray(res[1])[:n_real])
        out["pool_seconds"].append(dt)
        done = i * P + n_real
        eff = steps.sum() / max(steps.size, 1)
        print(f"pool {i + 1}/{n_pools}: {dt:7.1f} s  ({n_real / dt:.3f} cosmo/s)  "
              f"mean steps/lane {eff:.0f}", flush=True)
        if args.refit:
            all_steps = np.concatenate(out["steps"])
            coef = jnp.asarray(_refit(theta[:len(all_steps)], all_steps))
        _save(args, theta, k_h, out, done, compile_s, with_jacobians)

    tot = float(np.sum(out["pool_seconds"]))
    print(f"done: {done} cosmologies, steady GPU time {tot:.1f} s "
          f"({done / max(tot, 1e-9):.3f} cosmo/s), compile {compile_s:.1f} s", flush=True)


def _save(args, theta, k_h, out, done, compile_s, with_jacobians):
    logp = np.concatenate(out["logp"])
    data = dict(cosmo_params_samples=theta[:done], k_modes=k_h,
                power_spectra=10.0 ** logp, steps=np.concatenate(out["steps"]).astype(np.int32),
                pool_seconds=np.asarray(out["pool_seconds"]), compile_seconds=compile_s,
                n_done=done, config=json.dumps(vars(args)))
    if with_jacobians:
        data["dlogPk_dtheta"] = np.concatenate(out["jac"])
    tmp = args.output + ".tmp.npz"
    np.savez(tmp, **data)
    os.replace(tmp, args.output)
