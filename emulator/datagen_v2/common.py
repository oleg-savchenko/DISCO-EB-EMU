"""
Shared building blocks for the datagen_v2 prototypes.

Physics settings are identical to the production pipeline
(emulator/utils.py::_compute_matter_power_impl and generate_jacobians_fast.py):
lmax*=11, nqmax=3, rtol=atol=1e-4, max_steps=2048, Recfast, w0=-0.99, m_nu=0.06 eV.
"""

import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import diffrax as drx

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "emulator", "training_data"))
sys.path.insert(0, os.path.join(REPO, "emulator"))
sys.path.insert(0, HERE)

from prototype_fast_jacobians import (  # noqa: E402
    build_param, evolve_one_mode_raw, convert_to_output_variables, get_power,
    col_ns, col_As, col_z_analytic,
    LMAXG, LMAXGP, LMAXR, LMAXNU, NQMAX, NVAR, KP, LN10,
)
from solvers import Rodas5Flex  # noqa: E402

MAX_STEPS = int(os.environ.get("DG2_MAX_STEPS", "2048"))
RTOL = ATOL = float(os.environ.get("DG2_RTOL", "1e-4"))  # override only for convergence checks
TEST_DATA = os.path.join(REPO, "emulator", "training_data", "training_data_disco_eb_custom_k.npz")


KSTRIDE = int(os.environ.get("KSTRIDE", "1"))  # >1 only for quick CPU smoke tests


def load_test(n=None):
    d = np.load(TEST_DATA)
    sl = slice(None) if n is None else slice(0, n)
    ks = slice(None, None, KSTRIDE)
    return (d["cosmo_params_samples"][sl], d["k_modes"][ks], d["power_spectra"][sl][:, ks],
            d["dlogPk_dtheta"][sl][:, ks])


def _out_conv(param, kmodes, y_raw, h):
    yout = jax.vmap(lambda k, y: convert_to_output_variables(
        y=y[0], param=param, kmode=k, lmaxg=LMAXG, lmaxgp=LMAXGP, lmaxr=LMAXR,
        lmaxnu=LMAXNU, nqmax=NQMAX))(kmodes, y_raw)
    Pk = get_power(k=kmodes, y=yout, idx=4, param=param) * h**3
    return jnp.log10(Pk + 1e-30)


def solve_cosmo(cosmo6, k_h, solver, adjoint=None):
    """All k-modes of one cosmology (vmap over k, lockstep). Returns raw solution
    pieces plus per-mode attempted-step counts."""
    adjoint = drx.ForwardMode() if adjoint is None else adjoint
    param = build_param(cosmo6)
    h, z = cosmo6[2], cosmo6[5]
    kmodes = h * k_h
    aexp_out = jnp.atleast_1d(1.0 / (1.0 + z))
    tau_out = jax.vmap(lambda a: param["tau_of_a_spline"].evaluate(a))(aexp_out)
    tau_max = jnp.max(tau_out)
    y_raw, nacc, nsteps = jax.vmap(lambda k: evolve_one_mode_raw(
        tau_max=tau_max, tau_out=tau_out, param=param, kmode=k, solver=solver,
        adjoint=adjoint, max_steps=MAX_STEPS, rtol=RTOL, atol=ATOL))(kmodes)
    return param, kmodes, aexp_out, tau_out, y_raw, nsteps


def logpk_steps(cosmo6, k_h, solver, adjoint=None):
    param, kmodes, _, _, y_raw, nsteps = solve_cosmo(cosmo6, k_h, solver, adjoint)
    return _out_conv(param, kmodes, y_raw, cosmo6[2]), nsteps


def value_and_jac(cosmo6, k_h, solver):
    """log10 P and the full 6-column Jacobian in ONE forward pass:
    3 tangent lanes (omega_b, omega_cdm, h) through the ODE, analytic n_s/A_s/z."""
    def f3(theta3):
        c6 = jnp.array([theta3[0], theta3[1], theta3[2], cosmo6[3], cosmo6[4], cosmo6[5]])
        param, kmodes, aexp_out, tau_out, y_raw, nsteps = solve_cosmo(c6, k_h, solver)
        logp = _out_conv(param, kmodes, y_raw, theta3[2])
        return logp, (param, kmodes, aexp_out, tau_out, y_raw, nsteps)

    theta3 = cosmo6[:3]
    push = lambda v: jax.jvp(f3, (theta3,), (v,), has_aux=True)
    logp, J3, aux = jax.vmap(push)(jnp.eye(3))
    logp, J3 = logp[0], J3.T
    param, kmodes, aexp_out, tau_out, y_raw, nsteps = jax.tree_util.tree_map(lambda x: x[0], aux)
    cz = col_z_analytic(param, kmodes, aexp_out, tau_out, y_raw)
    J = jnp.stack([J3[:, 0], J3[:, 1], J3[:, 2], col_ns(cosmo6, k_h), col_As(k_h), cz],
                  axis=-1)
    return logp, J, nsteps


def timeit(fn, *args, n=1):
    """(first-call seconds incl. compile, best steady-state seconds over n calls)."""
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    first = time.time() - t0
    best = np.inf
    for _ in range(n):
        t0 = time.time()
        out = fn(*args)
        jax.block_until_ready(out)
        best = min(best, time.time() - t0)
    return first, best, out
