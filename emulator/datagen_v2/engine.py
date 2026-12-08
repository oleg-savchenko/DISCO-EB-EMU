"""
Sorted-lane engine: solve a pool of B cosmologies x Nk modes as B*Nk independent lanes,
ordered by a cost predictor so that lanes of similar length share a while_loop.

Exactness: every lane runs the production per-mode solve (same RHS, ICs, start time,
Rodas5 tableau, PID controller, rtol/atol, max_steps). Only *which lanes share a
vmapped loop* changes, so per-lane results equal the lockstep pipeline's up to
floating-point layout effects.

Cost model: a chunk of L lanes costs  max_steps(chunk) * L  lane-steps; sorting lanes by
predicted cost (k [1/Mpc] * tau_out, the number of oscillation periods the mode
integrates through) makes max ~ mean within each chunk.
"""

import math
import os

import numpy as np
import jax
import jax.numpy as jnp
import diffrax as drx

import common as C

_tm = jax.tree_util.tree_map

# Learned cost predictor (analyze_steps.py): per-k regression of log(steps) on
# [1, z, z^2, log(1+z), h, omega_cdm, omega_b]. Only orders lanes; never changes results.
_PRED = os.path.join(C.HERE, "results", "step_predictor.npz")
PRED_COEF = np.load(_PRED)["coef"] if os.path.exists(_PRED) else None


def _features(theta):
    z, h, oc, ob = theta[:, 5], theta[:, 2], theta[:, 1], theta[:, 0]
    return jnp.stack([jnp.ones_like(z), z, z ** 2, jnp.log1p(z), h, oc, ob], axis=1)


def _solve_sorted(theta, k_h, solver, L, adjoint, coef=None):
    """theta (B,6) -> params, kmodes (B,Nk), aexp (B,), tau_out (B,), y (B,Nk,1,NVAR), steps (B,Nk)."""
    B, Nk = theta.shape[0], k_h.shape[0]
    N = B * Nk
    n_chunks = math.ceil(N / L)
    pad = n_chunks * L - N

    params = jax.vmap(C.build_param)(theta)
    h, z = theta[:, 2], theta[:, 5]
    aexp = 1.0 / (1.0 + z)
    tau_out = jax.vmap(lambda p, a: p["tau_of_a_spline"].evaluate(a))(params, aexp)
    tau_out = jnp.reshape(tau_out, (B,))
    kmodes = h[:, None] * k_h[None, :]

    if coef is not None:
        key = _features(theta) @ coef                            # predicted log(steps)
    else:                                                       # fallback: k * tau_out
        key = jnp.log(kmodes * tau_out[:, None])
    key = jax.lax.stop_gradient(key.ravel())
    order = jnp.argsort(key)
    order_p = jnp.concatenate([order, order[:pad]]) if pad else order
    b_idx = (order_p // Nk).reshape(n_chunks, L)
    k_idx = (order_p % Nk).reshape(n_chunks, L)

    def one_lane(p, km, to):
        y, _, nst = C.evolve_one_mode_raw(
            tau_max=to, tau_out=to[None], param=p, kmode=km, solver=solver,
            adjoint=adjoint, max_steps=C.MAX_STEPS, rtol=C.RTOL, atol=C.ATOL)
        return y, nst

    def chunk(idx):
        bi, ki = idx
        p_l = _tm(lambda x: x[bi], params)
        return jax.vmap(one_lane)(p_l, kmodes[bi, ki], tau_out[bi])

    y_s, st_s = jax.lax.map(chunk, (b_idx, k_idx))            # (n_chunks, L, ...)
    y_s = y_s.reshape((n_chunks * L,) + y_s.shape[2:])[:N]
    st_s = st_s.reshape(-1)[:N]
    inv = jnp.zeros(N, dtype=order.dtype).at[order].set(jnp.arange(N, dtype=order.dtype))
    y = y_s[inv].reshape((B, Nk) + y_s.shape[1:])
    steps = st_s[inv].reshape(B, Nk)
    return params, kmodes, aexp, tau_out, y, steps


def default_coef(k_h):
    """Stored predictor if it matches this k-grid, else None (k*tau_out ordering)."""
    if PRED_COEF is not None and PRED_COEF.shape[1] == len(k_h):
        return jnp.asarray(PRED_COEF)
    return None


def make_spectra(k_h, L, mode="lu"):
    """jit fn: (theta (B,6), coef (7,Nk) or None) -> (log10 P (B,Nk), steps (B,Nk))."""
    solver = C.Rodas5Flex(mode=mode)
    k_h = jnp.asarray(k_h)

    def fn(theta, coef=None):
        params, kmodes, _, _, y, steps = _solve_sorted(theta, k_h, solver, L, drx.ForwardMode(),
                                                       coef)
        logp = jax.vmap(C._out_conv)(params, kmodes, y, theta[:, 2])
        return logp, steps
    return jax.jit(fn)


def make_value_and_jac(k_h, L, mode="lu_cls"):
    """jit fn: (theta (B,6), coef) -> (log10 P (B,Nk), J (B,Nk,6), steps (B,Nk)) in one pass:
    3 tangent directions (omega_b, omega_cdm, h), each perturbing that parameter of every
    cosmology in the pool at once (lanes of different cosmologies are independent), plus
    the analytic n_s / ln10^10 A_s / z columns."""
    solver = C.Rodas5Flex(mode=mode)
    k_h = jnp.asarray(k_h)

    def fn(theta, coef=None):
        B = theta.shape[0]
        rest = theta[:, 3:]

        def F(th3):
            th = jnp.concatenate([th3, rest], axis=1)
            params, kmodes, aexp, tau_out, y, steps = _solve_sorted(
                th, k_h, solver, L, drx.ForwardMode(), coef)
            logp = jax.vmap(C._out_conv)(params, kmodes, y, th3[:, 2])
            return logp, (params, kmodes, aexp, tau_out, y, steps)

        T = jnp.stack([jnp.zeros((B, 3)).at[:, j].set(1.0) for j in range(3)])
        push = lambda t: jax.jvp(F, (theta[:, :3],), (t,), has_aux=True)
        logp, J3, aux = jax.vmap(push)(T)                      # J3 (3, B, Nk)
        logp = logp[0]
        params, kmodes, aexp, tau_out, y, steps = _tm(lambda x: x[0], aux)
        cz = jax.vmap(lambda p, km, a, t, yy: C.col_z_analytic(p, km, a[None], t[None], yy))(
            params, kmodes, aexp, tau_out, y)
        cns = jax.vmap(lambda c: C.col_ns(c, k_h))(theta)
        cas = jnp.broadcast_to(C.col_As(k_h), cns.shape)
        J = jnp.stack([J3[0], J3[1], J3[2], cns, cas, cz], axis=-1)
        return logp, J, steps
    return jax.jit(fn)
