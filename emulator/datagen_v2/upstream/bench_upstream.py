#!/usr/bin/env python3
"""
Speed and accuracy of upstream DISCO-EB v2.5 (cosmo-sims/DISCO-EB, modax Rodas5P GPU
kernels, one ODE per GPU thread) for our training-data task, run in the separate env
/cfs/data/olsa2593/envs/discoeb2 inside the Ubuntu 24.04 container (sol/crun24).

Configurations
  matched : float64 kernels, no radiation-streaming approximation (RSA=0), lmax=11 for
            photons/polarisation/massless/massive nu, NQMAX=3, rtol=atol=1e-4 - as close
            to our fork's settings as the code allows.
  shipped : upstream defaults (float32 kernels, RSA on, lmax=15).
Same cosmology convention as emulator/utils.py: w0=-0.99, wa=0, cs2_DE=0.99, one
massive nu of 0.06 eV, N_eff(massless)=2.046, T_cmb=2.72548, Y_He=0.248, k_p=0.05.
P(k) is total matter (CDM + baryons + massive nu), as in our get_power(idx=4).

    python bench_upstream.py speed --config matched --batch 128,512
    python bench_upstream.py accuracy --config matched --n 32
"""
import argparse
import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import modax as _modax
import discoeb.solver._kernel as _K
import discoeb.solver._solver as _S
from discoeb import W0WACDM_MNU, solve_eb

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "..", "..", "training_data", "training_data_disco_eb_custom_k.npz")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
RTOL = 1e-4
LMAX = 11     # matched config: one lmax for photons, polarisation, massless and massive nu
NQ = 3        # matched config: massive-nu momentum bins
from discoeb.components._util import neutrino_momentum_bins
KEEP = _NU_Q = _NU_W = None


def set_truncation(lmax, nq):
    global LMAX, NQ, KEEP, _NU_Q, _NU_W
    LMAX, NQ = lmax, nq
    KEEP = ("delta_c", "delta_b", "rho_c", "rho_b", "rho_nu_massless", "rhonu", "amnu",
            *(f"psi_{i}_0" for i in range(nq)))
    _NU_Q, _NU_W, _ = neutrino_momentum_bins(nq)


set_truncation(LMAX, NQ)


def set_precision(p):
    def _m():
        if _modax.precision != p:
            _modax.set_precision(p)
        return _modax
    _K.modax = _m
    _S.modax = _m


def model(config):
    if config == "matched":
        set_precision("double")
        return W0WACDM_MNU.with_settings(LMAX_G=LMAX, LMAX_POL=LMAX, LMAX_NR=LMAX, LMAX_NU=LMAX,
                                         NQMAX=NQ, RSA=0)
    set_precision("single")
    return W0WACDM_MNU


def cosmology(M, th):
    ob, oc, h, ns, lnAs = th[0], th[1], th[2], th[3], th[4]
    return M.from_density_parameters(
        Omega_m=(ob + oc) / h**2, Omega_b=ob / h**2, H_0=100.0 * h,
        A_s=jnp.exp(lnAs) * 1e-10, n_s=ns, k_p=0.05, T_cmb=2.72548, Y_He=0.248,
        N_eff=2.046, N_mnu=1, m_nu=0.06, w_DE_0=-0.99, w_DE_a=0.0, cs2_DE=0.99)


def delta_m(vals, a):
    """(..., 7 + NQ, k, a) -> total-matter contrast (..., k, a), CDM + baryons + massive nu,
    with the massive-nu density perturbation formed exactly as upstream's delta_rho_nu."""
    v = [vals[..., i, :, :] for i in range(7 + NQ)]
    dc, db, rc, rb, rnu0, rhonu, amnu = v[:7]
    a = jnp.asarray(a)
    drnu = sum(_NU_W[i] * v[7 + i] * jnp.sqrt(1.0 + (a * amnu / _NU_Q[i]) ** 2) for i in range(NQ))
    return (rc * dc + rb * db + rnu0 * drnu) / (rc + rb + rnu0 * rhonu)


def log10_pk(th, delta, k_mpc):
    """(Mpc/h)^3, as in emulator/utils.py."""
    h, ns, As = th[2], th[3], jnp.exp(th[4]) * 1e-10
    P = 2 * jnp.pi**2 * As * (k_mpc / 0.05) ** (ns - 1) * k_mpc**-3 * delta**2 * h**3
    return jnp.log10(P)


def timed(f, *a):
    t0 = time.time()
    out = jax.block_until_ready(f(*a))
    return out, time.time() - t0


def tag(args):
    """File tag; the original matched truncation (lmax 11, 3 bins) keeps its old names."""
    if args.config == "matched" and (LMAX, NQ) != (11, 3):
        return f"matched_L{LMAX}_q{NQ}"
    return args.config


# ── speed ─────────────────────────────────────────────────────────────────────

def run_speed(args):
    M = model(args.config)
    d = np.load(TEST)
    theta_all = d["cosmo_params_samples"]
    # one shared k grid in 1/Mpc spanning our h/Mpc grid for every h in the prior
    k_mpc = np.geomspace(1e-5 * 0.64, 10.0 * 0.82, 420)
    res = {}
    for B in [int(b) for b in args.batch.split(",")]:
        def spectra(th, a):
            vals = solve_eb([cosmology(M, th[i]) for i in range(B)], k_mpc, a, keep=KEEP,
                            rtol=RTOL, atol=RTOL)
            return delta_m(vals, a)
        f = jax.jit(spectra)
        th0, th1 = jnp.asarray(theta_all[:B]), jnp.asarray(theta_all[B:2 * B])
        # (i) z = 0 for every cosmology (integrate to today; the most expensive endpoint)
        a1 = jnp.asarray([1.0])
        _, first = timed(f, th0, a1)
        _, steady = timed(f, th1, a1)
        print(f"[{tag(args)}] spectra B={B} a=[1]      first {first:7.1f} s  steady {steady:7.3f} s  "
              f"-> {B / steady:9.1f} cosmo/s", flush=True)
        res[f"spec_B{B}_z0"] = dict(first=first, steady=steady)
        # (ii) each cosmology at its own z: shared, sorted list of the batch's B scale factors
        a_b = jnp.sort(1.0 / (1.0 + th1[:, 5]))
        _, first2 = timed(f, th0, jnp.sort(1.0 / (1.0 + th0[:, 5])))
        _, steady2 = timed(f, th1, a_b)
        print(f"[{tag(args)}] spectra B={B} own z      first {first2:7.1f} s  steady {steady2:7.3f} s  "
              f"-> {B / steady2:9.1f} cosmo/s  (saves at {B} scale factors)", flush=True)
        res[f"spec_B{B}_ownz"] = dict(first=first2, steady=steady2)
        if args.jac:
            # P + d log10 P / d(omega_b, omega_c, h) by modax forward sensitivities, z = 0
            def one(th3, rest):
                th = jnp.concatenate([th3, rest])
                vals = solve_eb(cosmology(M, th), k_mpc, jnp.asarray([1.0]), keep=KEEP,
                                rtol=RTOL, atol=RTOL)
                return log10_pk(th, delta_m(vals, jnp.asarray([1.0]))[0, :, 0], jnp.asarray(k_mpc))

            def val_jac(th):
                th3, rest = th[:, :3], th[:, 3:]
                lp = jax.vmap(one)(th3, rest)
                J = jax.vmap(jax.jacfwd(one))(th3, rest)
                return lp, J
            g = jax.jit(val_jac)
            _, first3 = timed(g, th0)
            _, steady3 = timed(g, th1)
            print(f"[{tag(args)}] P+J(3)  B={B} a=[1]      first {first3:7.1f} s  steady {steady3:7.3f} s  "
                  f"-> {B / steady3:9.1f} cosmo/s", flush=True)
            res[f"pj_B{B}_z0"] = dict(first=first3, steady=steady3)
        if args.jac_batched:
            # one jvp per parameter over the WHOLE batch (that parameter perturbed in every
            # cosmology at once; rows are independent), so one launch carries all 3 columns
            def batched_lp(th3, rest, split):
                th = jnp.concatenate([th3, rest], axis=1)
                vals = solve_eb([cosmology(M, th[i]) for i in range(B)], k_mpc, jnp.asarray([1.0]),
                                keep=KEEP, rtol=RTOL, atol=RTOL, split_derivatives=split)
                dm = delta_m(vals, jnp.asarray([1.0]))[:, :, 0]
                return jax.vmap(lambda t, d_: log10_pk(t, d_, jnp.asarray(k_mpc)))(th, dm)
            T = jnp.stack([jnp.zeros((B, 3)).at[:, j].set(1.0) for j in range(3)])
            for split in (False, True):
                def vj(th, split=split):
                    th3, rest = th[:, :3], th[:, 3:]
                    push = lambda t: jax.jvp(lambda x: batched_lp(x, rest, split), (th3,), (t,))
                    lp, J = jax.vmap(push)(T)
                    return lp[0], J
                g2 = jax.jit(vj)
                _, f4 = timed(g2, th0)
                _, s4 = timed(g2, th1)
                print(f"[{tag(args)}] P+J(3) batched-jvp split={split} B={B}  first {f4:7.1f} s  "
                      f"steady {s4:7.3f} s  -> {B / s4:9.1f} cosmo/s", flush=True)
                res[f"pjb_B{B}_split{int(split)}"] = dict(first=f4, steady=s4)
    with open(os.path.join(OUT, f"speed_{tag(args)}_{args.batch.replace(',', '_')}.json"), "w") as fo:
        json.dump(res, fo, indent=1)


# ── accuracy vs our stored test set, on identical (k, z) ──────────────────────

def run_accuracy(args):
    M = model(args.config)
    d = np.load(TEST)
    theta, k_h = d["cosmo_params_samples"][:args.n], d["k_modes"]
    P_ref, J_ref = d["power_spectra"][:args.n], d["dlogPk_dtheta"][:args.n]
    lp_new, J_new = [], []
    t_tot = 0.0
    for i in range(args.n):
        th = jnp.asarray(theta[i])
        k_mpc = np.asarray(k_h * theta[i, 2])           # this cosmology's grid in 1/Mpc
        a = jnp.asarray([1.0 / (1.0 + theta[i, 5])])

        def lp_of(th3):
            t = jnp.concatenate([th3, th[3:]])
            vals = solve_eb(cosmology(M, t), k_mpc, a, keep=KEEP, rtol=RTOL, atol=RTOL)
            return log10_pk(t, delta_m(vals, a)[0, :, 0], jnp.asarray(k_mpc))
        t0 = time.time()
        lp_new.append(np.asarray(lp_of(th[:3])))
        if args.jac:
            J_new.append(np.asarray(jax.jacfwd(lp_of)(th[:3])))
        t_tot += time.time() - t0
    lp_new = np.stack(lp_new)
    dP = np.abs(10 ** lp_new / P_ref - 1)
    q = lambda x: (f"median {np.median(x):.1e} p90 {np.percentile(x, 90):.1e} "
                   f"p99 {np.percentile(x, 99):.1e} max {x.max():.1e}")
    print(f"[{tag(args)}] {args.n} cosmologies, |dP/P| vs our stored test set: {q(dP)}")
    for lo, hi in [(1e-5, 1e-2), (1e-2, 0.1), (0.1, 1.0), (1.0, 10.0)]:
        m = (k_h >= lo) & (k_h < hi)
        print(f"    k in [{lo:g}, {hi:g}) h/Mpc: {q(dP[:, m])}")
    res = dict(p_median=float(np.median(dP)), p_max=float(dP.max()), seconds=t_tot)
    if args.jac:
        J_new = np.stack(J_new)
        sc = np.sqrt(np.mean(J_ref[..., :3] ** 2, axis=(0, 1)))
        for c, nm in enumerate(["omega_b", "omega_cdm", "h"]):
            dj = np.abs(J_new[..., c] - J_ref[..., c]) / sc[c]
            print(f"    dJ/RMS {nm:9s}: {q(dj)}")
            res[f"j_{nm}_median"] = float(np.median(dj))
    np.savez(os.path.join(OUT, f"accuracy_{tag(args)}_{args.n}_rtol{RTOL:g}.npz"), log10_pk=lp_new,
             jac3=np.stack(J_new) if args.jac else np.zeros(0), seconds=t_tot)
    with open(os.path.join(OUT, f"accuracy_{tag(args)}_{args.n}.json"), "w") as fo:
        json.dump(res, fo, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["speed", "accuracy"])
    p.add_argument("--config", choices=["matched", "shipped"], default="matched")
    p.add_argument("--batch", default="128,512")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--jac", action="store_true")
    p.add_argument("--jac-batched", action="store_true")
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--lmax", type=int, default=11, help="matched config: lmax of all hierarchies")
    p.add_argument("--nq", type=int, default=3, help="matched config: massive-nu momentum bins")
    a = p.parse_args()
    RTOL = a.rtol
    set_truncation(a.lmax, a.nq)
    print("devices:", jax.devices(), "| modax", _modax.__file__, flush=True)
    {"speed": run_speed, "accuracy": run_accuracy}[a.what](a)
