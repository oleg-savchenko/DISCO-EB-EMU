#!/usr/bin/env python3
"""
How does the current Sobolev loss distribute its effort over the value term and the six
Jacobian columns?

1. Static: each column's share of the pooled raw derivative MSE, and the implied weight per
   unit of *relative* column error (the metric RMS(dJ_i)/RMS(J_i) we score with).
2. Dynamic: each term's share of the parameter update. For L = RMSE_fn + lam * RMSE_J (pooled
   over columns), the gradient splits exactly as
       grad L = g_fn + sum_i g_i,   g_fn = grad RMSE_fn,   g_i = lam/(12 RMSE_J) grad MSE_i
   (MSE_J = mean_i MSE_i over 6 columns). share_t = <g_t, g> / |g|^2 sums to 1.
   Evaluated on one training batch at initialisation, on a trained value-only model and on a
   trained Sobolev model.

    ~/bin/crun -e discoeb python diagnose_loss.py --data TRAIN.npz --models V.pkl S.pkl
"""
import argparse
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
jax.config.update("jax_enable_x64", True)
from train_sobolev import forward, init_params          # noqa: E402
from train import load_model                             # noqa: E402

NAMES = ["omega_b", "omega_cdm", "h", "n_s", "lnAs", "z"]


def shares(weights, h_params, ns, X, Y, J, lam=1.0):
    pm, ps, fm, fs = (jnp.asarray(ns[k]) for k in ("param_mean", "param_std", "feat_mean", "feat_std"))

    def f(w, hp, x):
        return forward(w, hp, pm, ps, fm, fs, x)

    def terms(w, hp):
        P = jax.vmap(lambda x: f(w, hp, x))(X)
        Jp = jax.vmap(jax.jacfwd(lambda x: f(w, hp, x)))(X)
        mse_fn = jnp.mean((P - Y) ** 2)
        mse_i = jnp.mean((Jp - J) ** 2, axis=(0, 1))        # (6,)
        return mse_fn, mse_i

    mse_fn, mse_i = terms(weights, h_params)
    rmse_J = jnp.sqrt(jnp.mean(mse_i))
    flat = lambda g: jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(g)])
    g_fn = flat(jax.grad(lambda w, hp: jnp.sqrt(terms(w, hp)[0]), argnums=(0, 1))(weights, h_params))
    g_cols = [lam / (12.0 * rmse_J) *
              flat(jax.grad(lambda w, hp, i=i: terms(w, hp)[1][i], argnums=(0, 1))(weights, h_params))
              for i in range(6)]
    g = g_fn + sum(g_cols)
    sh = [float(jnp.dot(t, g) / jnp.dot(g, g)) for t in [g_fn] + g_cols]
    nm = [float(jnp.linalg.norm(t)) for t in [g_fn] + g_cols]
    rel = np.sqrt(np.asarray(mse_i)) / np.sqrt(np.mean(np.asarray(J) ** 2, axis=(0, 1)))
    return float(jnp.sqrt(mse_fn)), float(rmse_J), rel, sh, nm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--batch", type=int, default=1024)
    a = p.parse_args()
    d = np.load(a.data)
    th, Pk, J = d["cosmo_params_samples"][:a.n_train], d["power_spectra"][:a.n_train], d["dlogPk_dtheta"][:a.n_train]
    Y = np.log10(Pk + 1e-30)

    # 1. static geometry
    rms = np.sqrt(np.mean(J ** 2, axis=(0, 1)))
    rng = th.max(0) - th.min(0)
    mass = rms ** 2 / np.sum(rms ** 2)
    print("Static geometry of the pooled raw derivative loss (training set):")
    print(f"{'column':10s} {'RMS(J)':>9s} {'box width':>10s} {'RMS(J)*width':>13s} {'loss share':>11s} "
          f"{'weight per unit rel. error':>27s}")
    w_rel = rms ** 2 / np.min(rms ** 2)
    for i, n in enumerate(NAMES):
        print(f"{n:10s} {rms[i]:9.3f} {rng[i]:10.4f} {rms[i] * rng[i]:13.3f} {100 * mass[i]:10.2f}% "
              f"{w_rel[i]:27.0f}x")

    # 2. dynamic shares
    sel = np.random.default_rng(0).choice(len(th), a.batch, replace=False)
    X, Yb, Jb = jnp.asarray(th[sel]), jnp.asarray(Y[sel]), jnp.asarray(J[sel])
    ns0 = dict(param_mean=th.mean(0), param_std=th.std(0), feat_mean=Y.mean(0), feat_std=Y.std(0))
    w0, h0 = init_params(6, [512, 512, 512], Y.shape[1], jax.random.PRNGKey(5), 1e-3, 1e-3, "normal")
    cases = [("initialisation", w0, h0, ns0)]
    for m in a.models:
        w, h, ns, _, _ = load_model(m)
        cases.append((os.path.basename(m), w, h, ns))
    print("\nShare of the parameter update (lambda = 1, pooled raw RMSE, one batch of", a.batch, "):")
    print(f"{'model':28s} {'RMSE_fn':>9s} {'RMSE_J':>8s} | {'value':>6s} " +
          " ".join(f"{n:>9s}" for n in NAMES) + " | relative column error RMS(dJ)/RMS(J)")
    for name, w, h, ns in cases:
        rf, rj, rel, sh, nm = shares(w, h, ns, X, Yb, Jb)
        print(f"{name:28s} {rf:9.2e} {rj:8.2e} | {100 * sh[0]:5.1f}% " +
              " ".join(f"{100 * s:8.1f}%" for s in sh[1:]) + " | " +
              " ".join(f"{r:.1e}" for r in rel))


if __name__ == "__main__":
    main()
