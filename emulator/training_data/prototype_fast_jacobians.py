#!/usr/bin/env python3
"""
prototype_fast_jacobians.py — Prototype and validation for faster ∂log10P(k)/∂θ.

Goal: speed up bulk Jacobian generation as done in generate_jacobians.py
(jit(vmap(jacfwd(log_pk)))) while keeping the Jacobians accurate.

Variants tested against the production path
(baseline = jacfwd 6-lane, Rodas5Transformed + drx.DirectAdjoint):

  V1  ForwardMode adjoint    : adjoint=drx.ForwardMode() instead of DirectAdjoint.
                               Same discrete algorithm, same AD semantics ->
                               identical Jacobians; only the loop machinery
                               changes (DirectAdjoint's cost scales with
                               max_steps even when fewer steps are taken).
  V2  V1 + LU sharing (DDM)  : Rodas5TransformedDDM wraps the Rosenbrock stage
                               matrix W = I/(h*gamma) - J in stop_gradient. The
                               tangent stage equations then reuse the primal LU
                               (decoupled direct method) and no second
                               derivatives of the RHS are formed. Primal is
                               bit-identical; tangents are approximate.
  V3  V1/V2 + analytic ns/As : n_s and ln10^10As never enter the ODE (they only
                               appear in get_power), so their columns are
                               analytic; 4 tangent lanes (ob, oc, h, z).
  V4  3 lanes + analytic z   : z also only enters via the output time, so its
                               column is (d log10 P/d tau) * dtau/dz with
                               d/dtau evaluated from one extra RHS call.
                               Only (ob, oc, h) go through the solver.

Ground truth: central finite differences at tight rtol (--fd).

Correctness run (login node, CPU):
    python3 prototype_fast_jacobians.py --fd
Timing run (GPU via sbatch, production shape):
    python3 prototype_fast_jacobians.py --bench --nk 420 --kmin 1e-5 --kmax 10 --batch 8
"""

import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import diffrax as drx

from discoeb.background import evolve_background
from discoeb.perturbations import (
    model_synchronous,
    adiabatic_ics_one_mode,
    determine_starting_time,
    convert_to_output_variables,
    VectorField,
    rms_norm_filtered,
    get_power,
)
# Pull in Rodas5Transformed and its module-level tableau constants
# (gamma, a21..a87, C21..C87, c2..c5, d1..d5).
from discoeb.ode_integrators_stiff import *  # noqa: F401,F403
from discoeb.ode_integrators_stiff import Rodas5Transformed


# ── Solver variant: decoupled direct method via stop_gradient ─────────────────

class Rodas5TransformedDDM(Rodas5Transformed):
    """Rodas5Transformed with the stage matrix treated as constant under AD.

    The only change vs the parent is stop_gradient around W before the LU
    factorisation. Under forward-mode AD (jacfwd/jvp):
      * tangents of each stage k_i are obtained by back-substitution with the
        primal LU (O(n^2) per tangent instead of O(n^3) for the LU-jvp);
      * the tangent of J = jacfwd(vf)(y0) has no consumers and is dead-code
        eliminated, so no Hessian-of-RHS work is done;
      * the primal trajectory is bit-identical to Rodas5Transformed.
    This reproduces the classical "decoupled direct method". NOTE: for a
    Rosenbrock method the Jacobian enters the update formula directly (there is
    no Newton iteration that could absorb the inexactness), so the tangent
    solution loses formal order — accuracy must be validated empirically.
    """

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump

        n = y0.shape[0]
        dt = terms.contr(t0, t1)

        dtC21 = C21 / dt
        dtC31 = C31 / dt
        dtC32 = C32 / dt
        dtC41 = C41 / dt
        dtC42 = C42 / dt
        dtC43 = C43 / dt
        dtC51 = C51 / dt
        dtC52 = C52 / dt
        dtC53 = C53 / dt
        dtC54 = C54 / dt
        dtC61 = C61 / dt
        dtC62 = C62 / dt
        dtC63 = C63 / dt
        dtC64 = C64 / dt
        dtC65 = C65 / dt
        dtC71 = C71 / dt
        dtC72 = C72 / dt
        dtC73 = C73 / dt
        dtC74 = C74 / dt
        dtC75 = C75 / dt
        dtC76 = C76 / dt
        dtC81 = C81 / dt
        dtC82 = C82 / dt
        dtC83 = C83 / dt
        dtC84 = C84 / dt
        dtC85 = C85 / dt
        dtC86 = C86 / dt
        dtC87 = C87 / dt

        dtd1 = dt * d1
        dtd2 = dt * d2
        dtd3 = dt * d3
        dtd4 = dt * d4
        dtd5 = dt * d5
        dtgamma = dt * gamma

        I = jnp.eye(n)
        J = jax.jacfwd(lambda y: terms.vf(t=t0, y=y, args=args))(y0)

        # === the one-line change vs Rodas5Transformed ===
        W = jax.lax.stop_gradient(I / dtgamma - J)

        LU, piv = jax.scipy.linalg.lu_factor(W)

        dT = jax.jacfwd(lambda t: terms.vf(t=t, y=y0, args=args))(t0)

        dy1 = terms.vf(t=t0, y=y0, args=args)
        rhs = dy1 + dtd1 * dT
        k1 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = y0 + a21 * k1
        du = terms.vf(t=t0 + c2 * dt, y=u, args=args)
        rhs = du + dtd2 * dT + dtC21 * k1
        k2 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = y0 + a31 * k1 + a32 * k2
        du = terms.vf(t=t0 + c3 * dt, y=u, args=args)
        rhs = du + dtd3 * dT + (dtC31 * k1 + dtC32 * k2)
        k3 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = y0 + a41 * k1 + a42 * k2 + a43 * k3
        du = terms.vf(t=t0 + c4 * dt, y=u, args=args)
        rhs = du + dtd4 * dT + (dtC41 * k1 + dtC42 * k2 + dtC43 * k3)
        k4 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = y0 + a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4
        du = terms.vf(t=t0 + c5 * dt, y=u, args=args)
        rhs = du + dtd5 * dT + (dtC51 * k1 + dtC52 * k2 + dtC53 * k3 + dtC54 * k4)
        k5 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = y0 + a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (dtC61 * k1 + dtC62 * k2 + dtC63 * k3 + dtC64 * k4 + dtC65 * k5)
        k6 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = u + k6
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (
            dtC71 * k1 + dtC72 * k2 + dtC73 * k3 + dtC74 * k4 + dtC75 * k5 + dtC76 * k6
        )
        k7 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        u = u + k7
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (
            dtC81 * k1
            + dtC82 * k2
            + dtC83 * k3
            + dtC84 * k4
            + dtC85 * k5
            + dtC86 * k6
            + dtC87 * k7
        )
        k8 = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        y1 = u + k8
        du = terms.vf(t=t0 + dt, y=u, args=args)

        dense_info = dict(y0=y0, y1=y1)
        return y1, k8, dense_info, None, drx.RESULTS.successful


# ── Solver variant: EXACT tangents with shared LU via iterative refinement ────

class Rodas5TransformedSharedLU(Rodas5Transformed):
    """Rodas5Transformed with exact forward-mode tangents that reuse the
    primal LU factorisation (staggered direct method, exact variant).

    Each stage solve k = W^-1 rhs is written as one step of differentiable
    iterative refinement around a stopped-gradient solve:

        k0 = stop_grad(LU^-1 rhs)
        k  = k0 + LU^-1 (rhs - W k0)     with W k0 a differentiable matvec

    Primal: rhs - W k0 ~ 0, so k = k0 (plus a tiny refinement correction).
    Tangent: dk0 = 0, hence dk = W^-1 (drhs - dW k0) — the EXACT derivative of
    the stage equation, with dW k0 = -(dJ) k0 + d(1/(dt*gamma)) k0 obtained by
    plain AD of the matvec (a Hessian-vector product; no O(n^3) work, unlike
    generic differentiation of lu_factor). Jacobians match Rodas5Transformed
    under jacfwd up to roundoff; only the cost changes."""

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump

        n = y0.shape[0]
        dt = terms.contr(t0, t1)

        dtC21 = C21 / dt
        dtC31 = C31 / dt
        dtC32 = C32 / dt
        dtC41 = C41 / dt
        dtC42 = C42 / dt
        dtC43 = C43 / dt
        dtC51 = C51 / dt
        dtC52 = C52 / dt
        dtC53 = C53 / dt
        dtC54 = C54 / dt
        dtC61 = C61 / dt
        dtC62 = C62 / dt
        dtC63 = C63 / dt
        dtC64 = C64 / dt
        dtC65 = C65 / dt
        dtC71 = C71 / dt
        dtC72 = C72 / dt
        dtC73 = C73 / dt
        dtC74 = C74 / dt
        dtC75 = C75 / dt
        dtC76 = C76 / dt
        dtC81 = C81 / dt
        dtC82 = C82 / dt
        dtC83 = C83 / dt
        dtC84 = C84 / dt
        dtC85 = C85 / dt
        dtC86 = C86 / dt
        dtC87 = C87 / dt

        dtd1 = dt * d1
        dtd2 = dt * d2
        dtd3 = dt * d3
        dtd4 = dt * d4
        dtd5 = dt * d5
        dtgamma = dt * gamma

        I = jnp.eye(n)
        J = jax.jacfwd(lambda y: terms.vf(t=t0, y=y, args=args))(y0)
        W = jax.lax.stop_gradient(I / dtgamma - J)
        LU, piv = jax.scipy.linalg.lu_factor(W)

        def solve(rhs):
            k0 = jax.lax.stop_gradient(
                jax.scipy.linalg.lu_solve((LU, piv), rhs))
            # differentiable W @ k0: J k0 via one jvp of the vector field
            Jk0 = jax.jvp(lambda yy: terms.vf(t=t0, y=yy, args=args),
                          (y0,), (k0,))[1]
            Wk0 = k0 / dtgamma - Jk0
            return k0 + jax.scipy.linalg.lu_solve((LU, piv), rhs - Wk0)

        dT = jax.jacfwd(lambda t: terms.vf(t=t, y=y0, args=args))(t0)

        dy1 = terms.vf(t=t0, y=y0, args=args)
        rhs = dy1 + dtd1 * dT
        k1 = solve(rhs)

        u = y0 + a21 * k1
        du = terms.vf(t=t0 + c2 * dt, y=u, args=args)
        rhs = du + dtd2 * dT + dtC21 * k1
        k2 = solve(rhs)

        u = y0 + a31 * k1 + a32 * k2
        du = terms.vf(t=t0 + c3 * dt, y=u, args=args)
        rhs = du + dtd3 * dT + (dtC31 * k1 + dtC32 * k2)
        k3 = solve(rhs)

        u = y0 + a41 * k1 + a42 * k2 + a43 * k3
        du = terms.vf(t=t0 + c4 * dt, y=u, args=args)
        rhs = du + dtd4 * dT + (dtC41 * k1 + dtC42 * k2 + dtC43 * k3)
        k4 = solve(rhs)

        u = y0 + a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4
        du = terms.vf(t=t0 + c5 * dt, y=u, args=args)
        rhs = du + dtd5 * dT + (dtC51 * k1 + dtC52 * k2 + dtC53 * k3 + dtC54 * k4)
        k5 = solve(rhs)

        u = y0 + a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (dtC61 * k1 + dtC62 * k2 + dtC63 * k3 + dtC64 * k4 + dtC65 * k5)
        k6 = solve(rhs)

        u = u + k6
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (
            dtC71 * k1 + dtC72 * k2 + dtC73 * k3 + dtC74 * k4 + dtC75 * k5 + dtC76 * k6
        )
        k7 = solve(rhs)

        u = u + k7
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (
            dtC81 * k1
            + dtC82 * k2
            + dtC83 * k3
            + dtC84 * k4
            + dtC85 * k5
            + dtC86 * k6
            + dtC87 * k7
        )
        k8 = solve(rhs)

        y1 = u + k8
        du = terms.vf(t=t0 + dt, y=u, args=args)

        dense_info = dict(y0=y0, y1=y1)
        return y1, k8, dense_info, None, drx.RESULTS.successful


# ── Perturbation solve with configurable solver/adjoint/rtol ──────────────────

LMAXG = LMAXGP = LMAXR = LMAXNU = 11
NQMAX = 3
NVAR = 7 + (LMAXG + 1) + (LMAXGP + 1) + (LMAXR + 1) + NQMAX * (LMAXNU + 1) + 2
KP = 0.05
LN10 = float(np.log(10.0))


def evolve_one_mode_raw(*, tau_max, tau_out, param, kmode, solver, adjoint,
                        max_steps, rtol, atol):
    """perturbations.evolve_one_mode with solver/adjoint/tolerances injectable,
    production hierarchy settings (lmax*=11, nqmax=3), returning the raw state
    and the number of solver steps."""
    model = drx.ODETerm(VectorField(
        lambda tau, y, args: model_synchronous(
            tau=tau, y=y, param=args[0], kmode=args[1],
            lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR, lmaxnu=LMAXNU, nqmax=NQMAX)))

    tau_start = determine_starting_time(param=param, k=kmode)
    tau_start = 0.99 * jnp.minimum(jnp.min(tau_out), tau_start)

    y0 = adiabatic_ics_one_mode(
        tau=tau_start, param=param, kmode=kmode, nvar=NVAR,
        lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR, lmaxnu=LMAXNU, nqmax=NQMAX)

    sol = drx.diffeqsolve(
        terms=model,
        solver=solver,
        t0=tau_start,
        t1=tau_max,
        dt0=jnp.minimum(tau_start / 4, 0.5 * (tau_max - tau_start)),
        y0=y0,
        saveat=drx.SaveAt(ts=tau_out),
        stepsize_controller=drx.PIDController(
            rtol=rtol, atol=atol,
            norm=lambda t: rms_norm_filtered(
                t, jnp.array([0, 2, 3, 5, 6, 7]),
                jnp.array([1, kmode**2, 1, 1, 1 / kmode**2, 1])),
            pcoeff=0.25, icoeff=0.80, dcoeff=0.0, factormax=20.0, factormin=0.3),
        max_steps=max_steps,
        args=(param, kmode),
        adjoint=adjoint,
    )
    return sol.ys, sol.stats['num_accepted_steps'], sol.stats['num_steps']


def build_param(cosmo6):
    """Background + thermodynamics for one cosmology (utils.py conventions)."""
    ob_h2, omc_h2, h, ns, lnAs, z = cosmo6
    Neff = 3.046
    N_nu_mass = 1.0
    Tnu = (4.0 / 11.0) ** (1.0 / 3.0)
    param = {
        'Omegam': (omc_h2 + ob_h2) / h**2,
        'Omegab': ob_h2 / h**2,
        'w_DE_0': -0.99,
        'w_DE_a': 0.0,
        'cs2_DE': 0.99,
        'Omegak': 0.0,
        'A_s':    jnp.exp(lnAs) * 1e-10,
        'n_s':    ns,
        'H0':     h * 100,
        'Tcmb':   2.72548,
        'YHe':    0.248,
        'Neff':   Neff - N_nu_mass * (Tnu / ((4.0 / 11.0) ** (1.0 / 3.0))) ** 4,
        'Nmnu':   N_nu_mass,
        'mnu':    0.06,
        'k_p':    KP,
    }
    return evolve_background(param=param, thermo_module='RECFAST')


def solve_raw(cosmo6, k_h, *, solver, adjoint, max_steps, rtol, atol):
    """Solve all modes; return everything needed downstream."""
    param = build_param(cosmo6)
    h = cosmo6[2]
    z = cosmo6[5]
    kmodes = h * k_h  # 1/Mpc
    aexp_out = jnp.atleast_1d(1.0 / (1.0 + z))
    tau_out = jax.vmap(lambda a: param['tau_of_a_spline'].evaluate(a))(aexp_out)
    tau_max = jnp.max(tau_out)

    y_raw, nacc, nsteps = jax.vmap(lambda k: evolve_one_mode_raw(
        tau_max=tau_max, tau_out=tau_out, param=param, kmode=k,
        solver=solver, adjoint=adjoint, max_steps=max_steps,
        rtol=rtol, atol=atol))(kmodes)
    return param, kmodes, aexp_out, tau_out, y_raw, nacc, nsteps


def log_pk(cosmo6, k_h, *, solver, adjoint, max_steps, rtol, atol):
    """log10 P(k) [(Mpc/h)^3] on k_h [h/Mpc] — mirrors utils._compute_matter_power_impl."""
    param, kmodes, _, _, y_raw, _, _ = solve_raw(
        cosmo6, k_h, solver=solver, adjoint=adjoint, max_steps=max_steps,
        rtol=rtol, atol=atol)
    h = cosmo6[2]
    yout = jax.vmap(lambda k, y: convert_to_output_variables(
        y=y[0], param=param, kmode=k,
        lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR, lmaxnu=LMAXNU, nqmax=NQMAX)
    )(kmodes, y_raw)
    Pk = get_power(k=kmodes, y=yout, idx=4, param=param) * h**3
    return jnp.log10(Pk + 1e-30)


# ── Analytic Jacobian columns ─────────────────────────────────────────────────
# P(k) = 2 pi^2 A_s (k/k_p)^(n_s-1) k^-3 deltam^2 h^3 with deltam independent
# of (n_s, A_s), and the trajectory independent of z (z only sets the output
# time), hence exactly:
#   d log10 P / d n_s        = log10(k[1/Mpc] / k_p)
#   d log10 P / d ln10^10As  = 1 / ln 10
#   d log10 P / d z          = (2/ln10) (dlog deltam/dtau) * (dtau/da) * (-a^2)

def col_ns(cosmo6, k_h):
    return jnp.log10(cosmo6[2] * k_h / KP)


def col_As(k_h):
    return jnp.full_like(k_h, 1.0 / LN10)


def col_z_analytic(param, kmodes, aexp_out, tau_out, y_raw):
    a_out = aexp_out[0]
    tau = tau_out[0]

    def one_mode(k, y):
        f0 = model_synchronous(tau=tau, y=y, param=param, kmode=k,
                               lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR,
                               lmaxnu=LMAXNU, nqmax=NQMAX)
        deltam, ddeltam_dtau = jax.jvp(
            lambda yy: convert_to_output_variables(
                y=yy, param=param, kmode=k, lmaxg=LMAXG, lmaxgp=LMAXGP,
                lmaxr=LMAXR, lmaxnu=LMAXNU, nqmax=NQMAX)[4],
            (y,), (f0,))
        # .derivative() returns shape (1,) for scalar input -> squeeze
        dtau_da = jnp.squeeze(param['tau_of_a_spline'].derivative(a_out))
        dtau_dz = dtau_da * (-a_out**2)
        return (2.0 / LN10) * (ddeltam_dtau / deltam) * dtau_dz

    return jax.vmap(one_mode)(kmodes, y_raw[:, 0, :])


# ── Jacobian variants ─────────────────────────────────────────────────────────

def make_jac_6lane(solver, adjoint, max_steps, rtol, atol):
    """All 6 parameters through the solver (production semantics)."""
    def f(cosmo6, k_h):
        return log_pk(cosmo6, k_h, solver=solver, adjoint=adjoint,
                      max_steps=max_steps, rtol=rtol, atol=atol)
    return jax.jacfwd(f, argnums=0)


def make_jac_4lane(solver, adjoint, max_steps, rtol, atol):
    """(ob, oc, h, z) through the solver; n_s and lnAs analytic."""
    def f4(theta4, ns, lnAs, k_h):
        cosmo6 = jnp.array([theta4[0], theta4[1], theta4[2], ns, lnAs, theta4[3]])
        return log_pk(cosmo6, k_h, solver=solver, adjoint=adjoint,
                      max_steps=max_steps, rtol=rtol, atol=atol)
    jac4 = jax.jacfwd(f4, argnums=0)

    def full(cosmo6, k_h):
        theta4 = jnp.array([cosmo6[0], cosmo6[1], cosmo6[2], cosmo6[5]])
        J4 = jac4(theta4, cosmo6[3], cosmo6[4], k_h)          # (Nk, 4)
        return jnp.stack([J4[:, 0], J4[:, 1], J4[:, 2],
                          col_ns(cosmo6, k_h), col_As(k_h), J4[:, 3]], axis=-1)
    return full


def make_jac_3lane(solver, adjoint, max_steps, rtol, atol):
    """(ob, oc, h) through the solver; n_s, lnAs and z analytic.
    The raw solution needed for the z column rides along as jacfwd aux, so no
    extra primal solve is performed."""
    def f3(theta3, ns, lnAs, z, k_h):
        cosmo6 = jnp.array([theta3[0], theta3[1], theta3[2], ns, lnAs, z])
        param, kmodes, aexp_out, tau_out, y_raw, _, _ = solve_raw(
            cosmo6, k_h, solver=solver, adjoint=adjoint,
            max_steps=max_steps, rtol=rtol, atol=atol)
        yout = jax.vmap(lambda k, y: convert_to_output_variables(
            y=y[0], param=param, kmode=k,
            lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR, lmaxnu=LMAXNU,
            nqmax=NQMAX))(kmodes, y_raw)
        Pk = get_power(k=kmodes, y=yout, idx=4, param=param) * theta3[2]**3
        logp = jnp.log10(Pk + 1e-30)
        return logp, (param, kmodes, aexp_out, tau_out, y_raw)

    jac3 = jax.jacfwd(f3, argnums=0, has_aux=True)

    def full(cosmo6, k_h):
        J3, aux = jac3(cosmo6[:3], cosmo6[3], cosmo6[4], cosmo6[5], k_h)
        cz = col_z_analytic(*aux)
        return jnp.stack([J3[:, 0], J3[:, 1], J3[:, 2],
                          col_ns(cosmo6, k_h), col_As(k_h), cz], axis=-1)
    return full


def fd_jacobian(cosmo6, k_h, *, max_steps, rtol, atol, rel_eps=1e-2):
    """Central finite differences of log10 P — ground truth when run at tight rtol."""
    f = jax.jit(lambda c: log_pk(c, k_h, solver=Rodas5Transformed(),
                                 adjoint=drx.ForwardMode(),
                                 max_steps=max_steps, rtol=rtol, atol=atol))
    cols = []
    for i in range(6):
        eps = rel_eps * max(abs(float(cosmo6[i])), 0.1)
        e = jnp.zeros(6).at[i].set(eps)
        hi = f(cosmo6 + e)
        lo = f(cosmo6 - e)
        cols.append((hi - lo) / (2 * eps))
    return jnp.stack(cols, axis=-1)


# ── Comparison / timing driver ────────────────────────────────────────────────

PARAM_NAMES = ['omega_b', 'omega_cdm', 'h', 'n_s', 'lnAs', 'z']


def timed(fn, *args):
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    t_compile = time.time() - t0
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    t_run = time.time() - t0
    return out, t_compile - t_run, t_run


def compare(name, J, J_ref, ref_name):
    scale = jnp.max(jnp.abs(J_ref), axis=tuple(range(J_ref.ndim - 1)))
    rel = jnp.abs(J - J_ref) / scale
    print(f"\n  {name} vs {ref_name}: per-column max (median) error "
          f"relative to column scale")
    for i, pn in enumerate(PARAM_NAMES):
        print(f"    {pn:>10s}: {float(jnp.max(rel[..., i])):9.2e} "
              f"({float(jnp.median(rel[..., i])):9.2e})")
    print(f"    overall max: {float(jnp.max(rel)):.2e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nk', type=int, default=4)
    p.add_argument('--kmin', type=float, default=1e-3)
    p.add_argument('--kmax', type=float, default=1.0)
    p.add_argument('--max-steps', type=int, default=2048)
    p.add_argument('--rtol', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=1,
                   help='vmap the Jacobian over a batch of cosmologies '
                        '(mirrors generate_jacobians.py)')
    p.add_argument('--bench', action='store_true',
                   help='also time primal-only P(k) per adjoint')
    p.add_argument('--with-baseline', action='store_true',
                   help='include the DirectAdjoint production baseline')
    p.add_argument('--fd', action='store_true',
                   help='compute finite-difference ground truth (batch=1 only)')
    p.add_argument('--fd-rtol', type=float, default=1e-6)
    p.add_argument('--v2-rtols', type=float, nargs='*', default=None,
                   help='additional rtol values at which to test the DDM variant')
    p.add_argument('--variants', type=str, nargs='*', default=None,
                   help='subset of variants to run, by prefix (e.g. V2 V5)')
    args = p.parse_args()

    print(f"devices: {jax.devices()}")
    k_h = jnp.geomspace(args.kmin, args.kmax, args.nk)
    cosmo = jnp.array([0.02237, 0.1200, 0.6736, 0.9649, 3.044, 1.0])
    rt = args.rtol
    print(f"n = {NVAR}, Nk = {args.nk}, k in [{args.kmin}, {args.kmax}] h/Mpc, "
          f"max_steps = {args.max_steps}, rtol = {rt}, batch = {args.batch}")

    if args.batch > 1:
        rng = np.random.default_rng(0)
        lo = np.array([0.01865, 0.05, 0.64, 0.84, 1.61, 0.0])
        hi = np.array([0.02625, 0.255, 0.82, 1.1, 3.91, 5.0])
        cosmos = jnp.array(rng.uniform(lo, hi, size=(args.batch, 6)))
    else:
        cosmos = cosmo[None, :]

    def batched(jac_fn):
        if args.batch > 1:
            return jax.jit(jax.vmap(jac_fn, in_axes=(0, None)))
        return jax.jit(lambda c, k: jac_fn(c[0], k)[None])

    # step counts (informs max_steps and the DirectAdjoint padding cost)
    def steps_fn(c, k):
        _, _, _, _, _, nacc, nst = solve_raw(
            c, k, solver=Rodas5Transformed(), adjoint=drx.ForwardMode(),
            max_steps=args.max_steps, rtol=rt, atol=rt)
        return nacc, nst
    nacc, nst = jax.jit(jax.vmap(steps_fn, in_axes=(0, None)))(cosmos, k_h)
    print(f"\nsolver steps across batch*modes: accepted max {int(jnp.max(nacc))}, "
          f"median {float(jnp.median(nacc)):.0f}; total (incl. rejected) max "
          f"{int(jnp.max(nst))} (max_steps = {args.max_steps})")

    if args.bench:
        print("\n== primal-only log10 P(k) timings ==")
        for label, adjoint in [
            ('DirectAdjoint ', drx.DirectAdjoint()),
            ('ForwardMode   ', drx.ForwardMode()),
            ('RecursiveCkpt ', drx.RecursiveCheckpointAdjoint()),
        ]:
            def prim(c, k, a=adjoint):
                return log_pk(c, k, solver=Rodas5Transformed(), adjoint=a,
                              max_steps=args.max_steps, rtol=rt, atol=rt)
            fn = jax.jit(jax.vmap(prim, in_axes=(0, None)))
            _, tc, trun = timed(fn, cosmos, k_h)
            print(f"  {label}: compile {tc:7.1f}s  run {trun:8.3f}s "
                  f"({args.batch / trun:.3f} cosmo/s)")

    # FD ground truth first, so a failing variant cannot cost us the reference
    J_fd = None
    if args.fd and args.batch == 1:
        print(f"\ncomputing FD ground truth at rtol={args.fd_rtol:g} ...")
        t0 = time.time()
        J_fd = fd_jacobian(cosmo, k_h, max_steps=max(args.max_steps, 4096),
                           rtol=args.fd_rtol, atol=args.fd_rtol)[None]
        print(f"  done in {time.time() - t0:.1f}s", flush=True)

    print("\n== Jacobian variants ==")
    results = {}
    order = []

    def run(name, jac_fn):
        if args.variants and not any(name.startswith(v) for v in args.variants):
            return
        try:
            J, tc, trun = timed(batched(jac_fn), cosmos, k_h)
        except Exception as e:  # keep going; report the failure
            print(f"  {name}: FAILED — {type(e).__name__}: {e}", flush=True)
            return
        print(f"  {name}: compile {tc:7.1f}s  run {trun:8.3f}s "
              f"({args.batch / trun:.3f} jac/s)", flush=True)
        results[name] = (J, trun)
        order.append(name)

    if args.with_baseline:
        run('baseline (6-lane, DirectAdjoint)',
            make_jac_6lane(Rodas5Transformed(), drx.DirectAdjoint(),
                           args.max_steps, rt, rt))

    run('V1 (6-lane, ForwardMode, exact)',
        make_jac_6lane(Rodas5Transformed(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    run('V2 (6-lane, ForwardMode, DDM shared LU)',
        make_jac_6lane(Rodas5TransformedDDM(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    for extra_rt in (args.v2_rtols or []):
        run(f'V2 @ rtol={extra_rt:g}',
            make_jac_6lane(Rodas5TransformedDDM(), drx.ForwardMode(),
                           args.max_steps, extra_rt, extra_rt))
    run('V3 (4-lane + analytic ns/As, exact solver)',
        make_jac_4lane(Rodas5Transformed(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    run('V4 (3-lane + analytic ns/As/z, exact solver)',
        make_jac_3lane(Rodas5Transformed(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    run('V5 (3-lane + analytic ns/As/z, DDM shared LU)',
        make_jac_3lane(Rodas5TransformedDDM(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    run('V6 (6-lane, exact shared LU)',
        make_jac_6lane(Rodas5TransformedSharedLU(), drx.ForwardMode(),
                       args.max_steps, rt, rt))
    run('V7 (3-lane + analytic ns/As/z, exact shared LU)',
        make_jac_3lane(Rodas5TransformedSharedLU(), drx.ForwardMode(),
                       args.max_steps, rt, rt))

    if not order:
        print("no variants ran successfully")
        return
    ref_name = order[0]
    J_ref = results[ref_name][0]

    if J_fd is not None:
        results['FD truth'] = (J_fd, None)
        print("\n== accuracy vs FD ground truth ==")
        for name in order:
            compare(name, results[name][0], J_fd, 'FD')

    print(f"\n== accuracy vs {ref_name} ==")
    for name in order[1:]:
        compare(name, results[name][0], J_ref, ref_name)

    print("\n== Jacobian sample (first cosmology) ==")
    np.set_printoptions(precision=4, suppress=False)
    print("k [h/Mpc]:", np.array(k_h)[:8], "...")
    print(f"{ref_name} (first 4 k rows):\n", np.array(J_ref[0][:4]))
    if 'FD truth' in results:
        print("FD truth (first 4 k rows):\n", np.array(results['FD truth'][0][0][:4]))


if __name__ == '__main__':
    main()
