#!/usr/bin/env python3
"""
prototype_extended_params.py — Do the fast-Jacobian tricks survive extended
cosmologies? Tests a 9-parameter space:

    theta = (omega_b, omega_cdm, h, n_s, ln10^10As, z, w0, wa, mnu)

with dynamical dark energy (w0, wa) and a varied neutrino mass, against:

  V1x  jacfwd 9-lane, Rodas5Transformed + ForwardMode        (exact reference)
  V7x  6 ODE lanes (omega_b, omega_cdm, h, w0, wa, mnu) with the exact
       shared-LU solver + analytic n_s/A_s/z columns
  FD   central finite differences at tight rtol               (ground truth)

Reuses the solvers and helpers from prototype_fast_jacobians.py.

Correctness (GPU, small k set):
    python3 prototype_extended_params.py --fd
Timing (GPU, production shape):
    python3 prototype_extended_params.py --bench --nk 420 --kmin 1e-5 --kmax 10 --batch 8
"""

import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import diffrax as drx

from discoeb.background import evolve_background
from discoeb.perturbations import convert_to_output_variables, get_power

import prototype_fast_jacobians as pf
from prototype_fast_jacobians import (
    Rodas5TransformedSharedLU, Rodas5Transformed,
    evolve_one_mode_raw, col_ns, col_As, col_z_analytic,
    LMAXG, LMAXGP, LMAXR, LMAXNU, NQMAX, KP, timed,
)

PARAM_NAMES9 = ['omega_b', 'omega_cdm', 'h', 'n_s', 'lnAs', 'z',
                'w0', 'wa', 'mnu']
ODE_IDX = [0, 1, 2, 6, 7, 8]        # lanes that must go through the solver


def build_param9(c9):
    ob_h2, omc_h2, h, ns, lnAs, z, w0, wa, mnu = c9
    Neff = 3.046
    N_nu_mass = 1.0
    Tnu = (4.0 / 11.0) ** (1.0 / 3.0)
    param = {
        'Omegam': (omc_h2 + ob_h2) / h**2,
        'Omegab': ob_h2 / h**2,
        'w_DE_0': w0,
        'w_DE_a': wa,
        'cs2_DE': 0.99,
        'Omegak': 0.0,
        'A_s':    jnp.exp(lnAs) * 1e-10,
        'n_s':    ns,
        'H0':     h * 100,
        'Tcmb':   2.72548,
        'YHe':    0.248,
        'Neff':   Neff - N_nu_mass * (Tnu / ((4.0 / 11.0) ** (1.0 / 3.0))) ** 4,
        'Nmnu':   N_nu_mass,
        'mnu':    mnu,
        'k_p':    KP,
    }
    return evolve_background(param=param, thermo_module='RECFAST')


def solve_raw9(c9, k_h, *, solver, adjoint, max_steps, rtol, atol):
    param = build_param9(c9)
    h = c9[2]
    z = c9[5]
    kmodes = h * k_h
    aexp_out = jnp.atleast_1d(1.0 / (1.0 + z))
    tau_out = jax.vmap(lambda a: param['tau_of_a_spline'].evaluate(a))(aexp_out)
    tau_max = jnp.max(tau_out)
    y_raw, nacc, nst = jax.vmap(lambda k: evolve_one_mode_raw(
        tau_max=tau_max, tau_out=tau_out, param=param, kmode=k,
        solver=solver, adjoint=adjoint, max_steps=max_steps,
        rtol=rtol, atol=atol))(kmodes)
    return param, kmodes, aexp_out, tau_out, y_raw, nacc, nst


def logpk_from(param, kmodes, y_raw, h):
    yout = jax.vmap(lambda k, y: convert_to_output_variables(
        y=y[0], param=param, kmode=k,
        lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR, lmaxnu=LMAXNU,
        nqmax=NQMAX))(kmodes, y_raw)
    Pk = get_power(k=kmodes, y=yout, idx=4, param=param) * h**3
    return jnp.log10(Pk + 1e-30)


def log_pk9(c9, k_h, *, solver, adjoint, max_steps, rtol, atol):
    param, kmodes, _, _, y_raw, _, _ = solve_raw9(
        c9, k_h, solver=solver, adjoint=adjoint, max_steps=max_steps,
        rtol=rtol, atol=atol)
    return logpk_from(param, kmodes, y_raw, c9[2])


def make_jac_9lane(solver, adjoint, max_steps, rtol, atol):
    def f(c9, k_h):
        return log_pk9(c9, k_h, solver=solver, adjoint=adjoint,
                       max_steps=max_steps, rtol=rtol, atol=atol)
    return jax.jacfwd(f, argnums=0)


def make_jac_6ode(solver, adjoint, max_steps, rtol, atol):
    """6 ODE lanes (ob, oc, h, w0, wa, mnu); n_s/A_s/z analytic; z-column
    aux rides on the jacfwd primal (no extra solve)."""
    def f6(theta6, ns, lnAs, z, k_h):
        c9 = jnp.array([theta6[0], theta6[1], theta6[2], ns, lnAs, z,
                        theta6[3], theta6[4], theta6[5]])
        param, kmodes, aexp_out, tau_out, y_raw, _, _ = solve_raw9(
            c9, k_h, solver=solver, adjoint=adjoint,
            max_steps=max_steps, rtol=rtol, atol=atol)
        logp = logpk_from(param, kmodes, y_raw, theta6[2])
        return logp, (param, kmodes, aexp_out, tau_out, y_raw)

    jac6 = jax.jacfwd(f6, argnums=0, has_aux=True)

    def full(c9, k_h):
        theta6 = c9[jnp.array(ODE_IDX)]
        J6, aux = jac6(theta6, c9[3], c9[4], c9[5], k_h)     # (Nk, 6)
        cz = col_z_analytic(*aux)
        return jnp.stack([J6[:, 0], J6[:, 1], J6[:, 2],
                          col_ns(c9, k_h), col_As(k_h), cz,
                          J6[:, 3], J6[:, 4], J6[:, 5]], axis=-1)
    return full


def fd_jacobian9(c9, k_h, *, max_steps, rtol, atol, rel_eps=1e-2):
    f = jax.jit(lambda c: log_pk9(c, k_h, solver=Rodas5Transformed(),
                                  adjoint=drx.ForwardMode(),
                                  max_steps=max_steps, rtol=rtol, atol=atol))
    cols = []
    for i in range(9):
        eps = rel_eps * max(abs(float(c9[i])), 0.1)
        e = jnp.zeros(9).at[i].set(eps)
        cols.append((f(c9 + e) - f(c9 - e)) / (2 * eps))
    return jnp.stack(cols, axis=-1)


def compare(name, J, J_ref, ref_name):
    scale = jnp.max(jnp.abs(J_ref), axis=tuple(range(J_ref.ndim - 1)))
    rel = jnp.abs(J - J_ref) / scale
    print(f"\n  {name} vs {ref_name}: per-column max (median) error "
          f"relative to column scale")
    for i, pn in enumerate(PARAM_NAMES9):
        print(f"    {pn:>10s}: {float(jnp.max(rel[..., i])):9.2e} "
              f"({float(jnp.median(rel[..., i])):9.2e})")
    print(f"    overall max: {float(jnp.max(rel)):.2e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nk', type=int, default=4)
    p.add_argument('--kmin', type=float, default=1e-3)
    p.add_argument('--kmax', type=float, default=1.0)
    p.add_argument('--max-steps', type=int, default=2048)
    p.add_argument('--rtol', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--fd', action='store_true')
    p.add_argument('--fd-rtol', type=float, default=1e-6)
    p.add_argument('--bench', action='store_true')
    args = p.parse_args()

    print(f"devices: {jax.devices()}")
    k_h = jnp.geomspace(args.kmin, args.kmax, args.nk)
    # non-phantom test point: w(a) = w0 + wa(1-a) in [-0.90, -0.80] for a<=1
    cosmo = jnp.array([0.02237, 0.1200, 0.6736, 0.9649, 3.044, 1.0,
                       -0.90, 0.10, 0.10])
    rt = args.rtol
    print(f"9-parameter space: {PARAM_NAMES9}")
    print(f"test point: {np.array(cosmo)}")
    print(f"Nk = {args.nk}, k in [{args.kmin}, {args.kmax}] h/Mpc, "
          f"rtol = {rt}, batch = {args.batch}", flush=True)

    if args.batch > 1:
        rng = np.random.default_rng(0)
        lo = np.array([0.01865, 0.05, 0.64, 0.84, 1.61, 0.0, -0.95, -0.2, 0.02])
        hi = np.array([0.02625, 0.255, 0.82, 1.1, 3.91, 5.0, -0.70, 0.2, 0.30])
        cosmos = jnp.array(rng.uniform(lo, hi, size=(args.batch, 9)))
    else:
        cosmos = cosmo[None, :]

    def batched(jac_fn):
        if args.batch > 1:
            return jax.jit(jax.vmap(jac_fn, in_axes=(0, None)))
        return jax.jit(lambda c, k: jac_fn(c[0], k)[None])

    J_fd = None
    if args.fd and args.batch == 1:
        print(f"\ncomputing FD ground truth at rtol={args.fd_rtol:g} ...")
        t0 = time.time()
        J_fd = fd_jacobian9(cosmo, k_h, max_steps=max(args.max_steps, 4096),
                            rtol=args.fd_rtol, atol=args.fd_rtol)[None]
        print(f"  done in {time.time() - t0:.1f}s", flush=True)

    results, order = {}, []

    def run(name, jac_fn):
        try:
            J, tc, trun = timed(batched(jac_fn), cosmos, k_h)
        except Exception as e:
            print(f"  {name}: FAILED — {type(e).__name__}: {e}", flush=True)
            return
        print(f"  {name}: compile {tc:7.1f}s  run {trun:8.3f}s "
              f"({args.batch / trun:.3f} jac/s)", flush=True)
        results[name] = J
        order.append(name)

    print("\n== Jacobian variants (9 parameters) ==")
    run('V1x (9-lane, ForwardMode, exact)',
        make_jac_9lane(Rodas5Transformed(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    run('V7x (6 ODE lanes, exact shared LU + analytic ns/As/z)',
        make_jac_6ode(Rodas5TransformedSharedLU(), drx.ForwardMode(),
                      args.max_steps, rt, rt))

    if args.bench:
        print("\n== primal-only reference ==")
        def prim(c, k):
            return log_pk9(c, k, solver=Rodas5Transformed(),
                           adjoint=drx.ForwardMode(),
                           max_steps=args.max_steps, rtol=rt, atol=rt)
        fn = jax.jit(jax.vmap(prim, in_axes=(0, None)))
        _, tc, trun = timed(fn, cosmos, k_h)
        print(f"  primal: compile {tc:.1f}s  run {trun:.3f}s "
              f"({args.batch / trun:.3f} cosmo/s)")

    if J_fd is not None:
        print("\n== accuracy vs FD ground truth ==")
        for name in order:
            compare(name, results[name], J_fd, 'FD')

    if len(order) == 2:
        print("\n== V7x vs V1x ==")
        compare(order[1], results[order[1]], results[order[0]], order[0])


if __name__ == '__main__':
    main()
