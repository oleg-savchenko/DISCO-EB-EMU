#!/usr/bin/env python3
"""Checks for gen_upstream.py on 2 cosmologies: the in-kernel d delta_m / d ln a against a
finite difference of delta_m on a dense a grid from the same solve, and delta_m against the
host-side assembly of bench_upstream.py."""
import numpy as np
import jax
import jax.numpy as jnp
import bench_upstream as BU
import gen_upstream as G
from discoeb import solve_eb

BU.set_truncation(11, 3)
M = BU.model("matched")
th = np.load(BU.TEST)["cosmo_params_samples"][:2]
lna = np.linspace(np.log(0.15), 0.0, 801)
a = np.exp(lna)
k = G.K_MPC[::40]
vals = np.asarray(solve_eb([BU.cosmology(M, jnp.asarray(t)) for t in th], k, a,
                           keep=G.KEEP, extra=(G.MatterOut,), rtol=1e-6, atol=1e-6))
dm, ddm = vals[:, 0], vals[:, 1]                      # (2, k, a)
fd = np.gradient(dm, lna, axis=-1, edge_order=2)
rel = np.abs(ddm - fd)[..., 2:-2] / np.abs(ddm)[..., 2:-2].max(axis=-1, keepdims=True)
print(f"d delta_m/d ln a vs finite difference: median {np.median(rel):.1e}  max {rel.max():.1e}")
host = np.asarray(BU.delta_m(jnp.asarray(np.asarray(solve_eb(
    [BU.cosmology(M, jnp.asarray(t)) for t in th], k, a, keep=BU.KEEP, rtol=1e-6, atol=1e-6))), a))
print(f"delta_m vs host assembly: max rel {np.max(np.abs(dm / host - 1)):.1e}")
