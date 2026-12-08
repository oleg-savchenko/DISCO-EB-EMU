#!/usr/bin/env python3
"""
Training/test data from upstream DISCO-EB v2.5 (modax GPU kernels), for the vanilla-vs-Sobolev
study at cheap data. Run in the discoeb2 env inside sol/crun24 (gpu_job_gen_upstream.sh).

Setup (the "matched" configuration of bench_upstream.py): float64 kernels, RSA off, lmax 11 for
all hierarchies, 3 massive-nu bins, rtol = atol = 1e-4; the cosmology convention of
emulator/utils.py (w0 = -0.99, wa = 0, cs2 = 0.99, one 0.06 eV neutrino, N_eff(massless) 2.046).

Differences from the datasets made with our fork:
  * k is a FIXED grid in 1/Mpc (upstream shares one k grid per launch) and P(k) is in Mpc^3.
    The h column of the Jacobian is therefore the derivative at fixed k [1/Mpc].
  * Each cosmology is still saved at its own z: a batch saves at all of its B scale factors
    and each cosmology keeps its own one.

Columns of dlogPk_dtheta = d log10 P / d(omega_b, omega_cdm, h, n_s, ln10^10 A_s, z):
  * omega_b, omega_cdm, h: modax forward sensitivities, one jvp per parameter seeded in every
    cosmology of the batch at once (cosmologies are independent);
  * n_s, ln A_s: analytic, log10(k / k_p) and 1/ln 10;
  * z: exact, from the time derivative of delta_m at the save point. The extra component
    MatterOut evaluates d delta_m / d ln a from the states' own rates (d_delta_c, d_delta_b and
    the l = 0 streaming equation for psi) inside the kernel; then d log10 P/dz = -(2 / ln 10) a  d ln delta_m / d ln a.

    python gen_upstream.py --num-samples 100000 --seed 1 --output X.npz [--jac] [--count 30000]
"""
import argparse
import math
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)
from discoeb.components._component import Component
from discoeb.components._util import neutrino_momentum_bins
from discoeb import solve_eb
import bench_upstream as BU

BOUNDS = np.array([[0.01865, 0.02625], [0.05, 0.255], [0.64, 0.82],
                   [0.84, 1.1], [1.61, 3.91], [0.0, 5.0]])
NAMES = np.array(["omega_b", "omega_cdm", "h", "n_s", "ln10^10A_s", "z"])
K_MPC = np.geomspace(1e-5 * 0.64, 10.0 * 0.82, 420)   # 1/Mpc; spans our old h/Mpc grid
K_P = 0.05
NQ = 3


class MatterOut(Component):
    """Total-matter contrast (CDM + baryons + massive nu) and its rate d delta_m / d ln a.

    delta_m = (rho_c d_c + rho_b d_b + drho_nu) / (rho_c + rho_b + rho_nu), with drho_nu formed
    exactly as upstream's delta_rho_nu. Conformal-time rates: rho_c,b' = -3 aH rho_c,b,
    rho_nu' = -3 aH (rho_nu + p_nu), rho_nu_massless' = -4 aH rho_nu_massless, psi_i0' = -k v_i psi_i1 + (h'/6) dlnf0_i,
    d/dtau sqrt(1 + (a m / q)^2) = aH (a m / q)^2 / sqrt(...)."""

    def __init__(self, **settings):
        super().__init__(**settings)
        q, w, dlnf0 = neutrino_momentum_bins(NQ)
        self.inv_q = tuple(1.0 / float(x) for x in q)
        self.weight = tuple(float(x) for x in w)
        self.dlnf0 = tuple(float(x) for x in dlnf0)

    def delta_m(self, rho_c, rho_b, rho_nu_massless, rhonu, delta_c, delta_b, a, amnu, psi):
        drnu = 0.0
        for i in range(len(self.inv_q)):
            drnu += self.weight[i] * psi[i, 0] * math.sqrt(1.0 + (a * amnu * self.inv_q[i]) ** 2)
        num = rho_c * delta_c + rho_b * delta_b + rho_nu_massless * drnu
        return num / (rho_c + rho_b + rho_nu_massless * rhonu)

    def ddelta_m_dlna(self, rho_c, rho_b, rho_nu_massless, rhonu, pnu, delta_c, delta_b,
                      d_delta_c, d_delta_b, a, amnu, aH, psi, k, h_prime):
        # psi_i0' = -k v_i psi_i1 + (h'/6) dlnf0_i, upstream's stream() for l = 0 (the keep hook
        # exposes only scalar states' rates, so the matrix state's rate is written out here)
        s = 0.0      # sum w psi0 e
        ds = 0.0     # d/dtau of the sum
        for i in range(len(self.inv_q)):
            x2 = (a * amnu * self.inv_q[i]) ** 2
            e = math.sqrt(1.0 + x2)
            s += self.weight[i] * psi[i, 0] * e
            dpsi0 = -(k / e) * psi[i, 1] + (self.dlnf0[i] / 6.0) * h_prime
            ds += self.weight[i] * (dpsi0 * e + psi[i, 0] * aH * x2 / e)
        rnu = rho_nu_massless * rhonu
        num = rho_c * delta_c + rho_b * delta_b + rho_nu_massless * s
        den = rho_c + rho_b + rnu
        dnum = (rho_c * (d_delta_c - 3.0 * aH * delta_c) + rho_b * (d_delta_b - 3.0 * aH * delta_b)
                + rho_nu_massless * (ds - 4.0 * aH * s))
        dden = -3.0 * aH * (rho_c + rho_b) - 3.0 * aH * (rnu + rho_nu_massless * pnu)
        return (dnum / den - num * dden / (den * den)) / aH


KEEP = ("delta_m", "ddelta_m_dlna")


def log10_pk(th, dm, k):
    """log10 P [Mpc^3] for one cosmology; dm (..., k)."""
    As, ns = jnp.exp(th[4]) * 1e-10, th[3]
    return jnp.log10(2 * jnp.pi**2 * As * (k / K_P) ** (ns - 1) * k**-3 * dm**2)


def make_fns(M, B):
    k = jnp.asarray(K_MPC)

    def solve(th, a_sorted, rank):
        """th (B, 6); a_sorted (B,) strictly increasing; rank[i] = index of cosmology i's a."""
        vals = solve_eb([BU.cosmology(M, th[i]) for i in range(B)], K_MPC, a_sorted,
                        keep=KEEP, extra=(MatterOut,), rtol=BU.RTOL, atol=BU.RTOL)
        own = vals[jnp.arange(B), :, :, rank]          # (B, 2, k)
        return own[:, 0], own[:, 1]                     # delta_m, d delta_m / d ln a

    def spectra(th, a_sorted, rank):
        dm, ddm = solve(th, a_sorted, rank)
        return jax.vmap(log10_pk, in_axes=(0, 0, None))(th, dm, k), ddm / dm

    def with_jac(th, a_sorted, rank):
        th3, rest = th[:, :3], th[:, 3:]

        def f(x):
            return spectra(jnp.concatenate([x, rest], axis=1), a_sorted, rank)
        T = jnp.stack([jnp.zeros((B, 3)).at[:, j].set(1.0) for j in range(3)])
        (lp, dlnd), (J3, _) = jax.vmap(lambda t: jax.jvp(f, (th3,), (t,)))(T)
        return lp[0], dlnd[0], jnp.moveaxis(J3, 0, -1)  # (B,k), (B,k), (B,k,3)

    return jax.jit(spectra), jax.jit(with_jac)


def full_jacobian(th, dlnd, J3):
    n, nk = dlnd.shape
    J = np.zeros((n, nk, 6))
    J[..., :3] = J3
    J[..., 3] = np.log10(K_MPC / K_P)[None, :]
    J[..., 4] = 1.0 / np.log(10.0)
    a = 1.0 / (1.0 + th[:, 5])
    J[..., 5] = -(2.0 / np.log(10.0)) * a[:, None] * dlnd
    return J


def batch_inputs(th, B, n_real):
    """Sorted save times and each cosmology's rank; pad rows get distinct dummy z values."""
    th = np.array(th)
    if n_real < B:
        th[n_real:] = th[0]
        th[n_real:, 5] = 5.0 + 1e-3 * np.arange(1, B - n_real + 1)   # beyond the prior, unique
    a = 1.0 / (1.0 + th[:, 5])
    order = np.argsort(a)
    if np.any(np.diff(a[order]) <= 0):
        raise ValueError("duplicate z in a batch")
    rank = np.empty(B, dtype=np.int32)
    rank[order] = np.arange(B)
    return jnp.asarray(th), jnp.asarray(a[order]), jnp.asarray(rank)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, required=True, help="size of the LHS design")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=0, help="only the first COUNT rows (0 = all)")
    p.add_argument("--jac", action="store_true", help="also all 6 Jacobian columns")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--save-every", type=int, default=20, help="checkpoint every N batches")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    BU.set_truncation(11, NQ)
    M = BU.model("matched")
    theta = qmc.scale(qmc.LatinHypercube(d=6, seed=a.seed).random(a.num_samples),
                      BOUNDS[:, 0], BOUNDS[:, 1])
    n = a.count or a.num_samples
    theta = theta[:n]
    B = a.batch
    f_spec, f_jac = make_fns(M, B)

    lp = np.zeros((n, len(K_MPC)))
    dlnd = np.zeros((n, len(K_MPC)))
    J3 = np.zeros((n, len(K_MPC), 3)) if a.jac else None
    done, batch_s, compile_s = 0, [], 0.0
    if os.path.exists(a.output):
        d = np.load(a.output, allow_pickle=True)
        done = int(d["n_done"])
        lp[:done], dlnd[:done] = d["log10_pk"][:done], d["dlnd_dlna"][:done]
        if a.jac:
            J3[:done] = d["dlogPk_dtheta"][:done, :, :3]
        batch_s, compile_s = list(d["batch_seconds"]), float(d["compile_seconds"])
        print(f"resuming at {done}/{n}", flush=True)

    def save():
        out = dict(cosmo_params_samples=theta[:done], cosmo_params_names=NAMES, k_modes=K_MPC,
                   k_units="1/Mpc", power_spectra=10 ** lp[:done], log10_pk=lp[:done],
                   dlnd_dlna=dlnd[:done], n_done=done, batch_seconds=np.array(batch_s),
                   compile_seconds=compile_s, batch=B, lhs_seed=a.seed, lhs_n=a.num_samples)
        if a.jac:
            out["dlogPk_dtheta"] = full_jacobian(theta[:done], dlnd[:done], J3[:done])
        tmp = a.output + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, a.output)

    f = f_jac if a.jac else f_spec
    first = True
    nb = 0
    while done < n:
        m = min(B, n - done)
        args = batch_inputs(theta[done:done + m] if m == B else
                            np.concatenate([theta[done:done + m], np.zeros((B - m, 6))]), B, m)
        t0 = time.time()
        out = jax.block_until_ready(f(*args))
        dt = time.time() - t0
        if first and compile_s == 0.0:
            # the first call includes compilation: time a second call of the same batch
            t1 = time.time()
            out = jax.block_until_ready(f(*args))
            steady = time.time() - t1
            compile_s = dt - steady
            dt = steady
        first = False
        out = [np.asarray(o) for o in out]
        lp[done:done + m], dlnd[done:done + m] = out[0][:m], out[1][:m]
        if a.jac:
            J3[done:done + m] = out[2][:m]
        batch_s.append(dt)
        done += m
        nb += 1
        print(f"{done}/{n}  batch {dt:6.2f} s  ({B / dt:6.1f} cosmo/s)  compile {compile_s:.0f} s",
              flush=True)
        if nb % a.save_every == 0 or done == n:
            save()
    tot = sum(batch_s)
    print(f"done: {n} cosmologies, steady GPU time {tot:.1f} s ({n / tot:.1f} cosmo/s), "
          f"compile {compile_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
