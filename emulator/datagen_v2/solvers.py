"""
Rodas5 step variants for fast, exact data generation.

All variants run the same Rosenbrock tableau, step-size control and tolerances as the
production solver `discoeb.ode_integrators_stiff.Rodas5Transformed`. They differ only in
how the 8 stage systems  W k = rhs,  W = I/(dt*gamma) - J,  are solved, and in how
forward-mode tangents of those solves are formed:

  mode="lu"       production: k = lu_solve(lu_factor(W), rhs). Under jvp, JAX
                  differentiates lu_factor -> O(n^3) work per tangent lane per step.
  mode="lu_cls"   primal identical to "lu" (same LU, same lu_solve). Each solve is wrapped
                  in lax.custom_linear_solve with a Jacobian-free matvec
                  W x = x/(dt*gamma) - J x  (J x = one jvp of the RHS). The tangent is then
                  the exact implicit-function derivative
                      dk = W^{-1} (d rhs - dW k),
                  reusing the primal LU; dW k is a Hessian-vector product (no O(n^3)).
                  Unlike the earlier SharedLU/V7 trick (k0 + LU^{-1}(rhs - W k0)), the primal
                  does no refinement work at all, so P(k) from a Jacobian run is the
                  production P(k) and the primal costs exactly what a spectra-only run costs.
  mode="inv_cls"  like "lu_cls" but every solve is a mat-vec with an explicit inverse
                  W^{-1} (computed once per step from the LU). Exact in exact arithmetic;
                  differs from "lu" only at round-off level (checked against "lu").
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import diffrax as drx

from discoeb.ode_integrators_stiff import *  # noqa: F401,F403  (tableau constants)
from discoeb.ode_integrators_stiff import Rodas5Transformed

_sg = jax.lax.stop_gradient


class Rodas5Flex(Rodas5Transformed):
    mode: str = eqx.field(static=True, default="lu")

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
        vf0 = lambda y: terms.vf(t=t0, y=y, args=args)

        if self.mode == "lu":
            J = jax.jacfwd(vf0)(y0)
            W = I / dtgamma - J
            LU, piv = jax.scipy.linalg.lu_factor(W)

            def solve(rhs):
                return jax.scipy.linalg.lu_solve((LU, piv), rhs)
        else:
            # W and its factorisation carry no tangents: built from stopped inputs.
            t0s, y0s, argss, dtgs = _sg(t0), _sg(y0), _sg(args), _sg(dtgamma)
            J = jax.jacfwd(lambda y: terms.vf(t=t0s, y=y, args=argss))(y0s)
            W = I / dtgs - J
            if self.mode == "lu_cls":
                LU, piv = jax.scipy.linalg.lu_factor(W)
                inner = lambda _mv, b: jax.scipy.linalg.lu_solve((LU, piv), b)
            elif self.mode == "inv_cls":
                LU, piv = jax.scipy.linalg.lu_factor(W)
                Winv = jax.scipy.linalg.lu_solve((LU, piv), I)
                inner = lambda _mv, b: Winv @ b
            else:
                raise ValueError(self.mode)

            def matvec(x):  # differentiable W x (tangents flow through y0, args, t0, dt)
                return x / dtgamma - jax.jvp(vf0, (y0,), (x,))[1]

            def solve(rhs):
                return jax.lax.custom_linear_solve(matvec, rhs, solve=inner)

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
        rhs = du + (dtC71 * k1 + dtC72 * k2 + dtC73 * k3 + dtC74 * k4 + dtC75 * k5
                    + dtC76 * k6)
        k7 = solve(rhs)

        u = u + k7
        du = terms.vf(t=t0 + dt, y=u, args=args)
        rhs = du + (dtC81 * k1 + dtC82 * k2 + dtC83 * k3 + dtC84 * k4 + dtC85 * k5
                    + dtC86 * k6 + dtC87 * k7)
        k8 = solve(rhs)

        y1 = u + k8
        dense_info = dict(y0=y0, y1=y1)
        return y1, k8, dense_info, None, drx.RESULTS.successful
