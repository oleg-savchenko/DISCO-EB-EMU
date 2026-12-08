#!/usr/bin/env python3
"""
emulator/pca/train_pca.py — P(k) emulator whose network predicts PCA coefficients of log10 P.

    log10 P(k; θ) = μ(k) + Σ_m c_m(θ) V_m(k),        m = 1..n_pca

μ and V come from an SVD of the TRAINING rows' log10 P (centred, unweighted, so the basis is
optimal for the same squared-dex error the loss uses). The MLP (train.py's CosmoPower-style
3×512 network with learnable activations) outputs the standardised coefficients c. Every loss
is computed on the reconstructed log10 P over all k, so the PCA is just a linear output layer
fixed in advance: it caps what the network can represent at the truncation error and, if the
residual solver noise in the targets is not low-rank, filters it.

Modes:
  --mode value     L = RMSE(log10 P)                                (as train.py)
  --mode sobolev   L = RMSE(log10 P) + λ · g · RMSE_pooled(ΔJ_i / RMS(J_i))
                   equal relative weight per Jacobian column (the winner of
                   emulator/loss_weighting; same as train_sobolev.py --jac-norm power
                   --jac-alpha 1). ΔJ = ∂(reconstruction)/∂θ − dlogPk_dtheta, all 6 columns.

Schedule, split, normalisation and optimiser are identical to train.py / train_sobolev.py (the
validation split is the same rows for the same seed). Saves a dict with format "pca_v1"; see
eval_pca.py.

    ~/bin/crun -e discoeb python emulator/pca/train_pca.py --data D.npz --n-train 10000 \
        --mode sobolev --n-pca 96 --seed 5 --output emulator/runs/pca/x.pkl
"""
import argparse
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
from jax import jit, vmap, value_and_grad, random
import numpy as np
import optax
from tqdm import trange

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import forward, init_params          # noqa: E402  (same network as train.py)
from utils import COSMO_PARAM_NAMES             # noqa: E402

jax.config.update("jax_enable_x64", True)


def fit_pca(Y_tr, n_pca):
    """Centred SVD of the training log10 P: returns mean (K,), components (n_pca, K), and the
    fraction of variance left out."""
    mu = Y_tr.mean(axis=0)
    _, S, Vt = np.linalg.svd(Y_tr - mu, full_matrices=False)
    ev = S**2 / np.sum(S**2)
    return mu, Vt[:n_pca], float(1.0 - ev[:n_pca].sum())


def make_model_fn(pm, ps, fm, fs, pca_mean, pca_V):
    """θ (6,) -> log10 P (K,) through the coefficient network and the PCA reconstruction."""
    def f(weights, h_params, x):
        c = forward(weights, h_params, pm, ps, fm, fs, x)     # de-standardised coefficients
        return pca_mean + c @ pca_V
    return f


def make_losses(f, lam, jac_scale, mode):
    def parts(weights, h_params, X, Y, J):
        pred = vmap(lambda x: f(weights, h_params, x))(X)
        l_fn = jnp.sqrt(jnp.mean((pred - Y) ** 2))
        if mode == "value":
            return l_fn, l_fn, jnp.zeros(())
        Jp = vmap(jax.jacfwd(lambda x: f(weights, h_params, x)))(X)
        l_d = jnp.sqrt(jnp.mean(((Jp - J) * jac_scale) ** 2))
        return l_fn + lam * l_d, l_fn, lam * l_d

    return (lambda *a: parts(*a)[0]), jit(parts)


def train(args):
    d = np.load(args.data)
    th = np.asarray(d["cosmo_params_samples"][:args.n_train or None], dtype=np.float64)
    Y = np.log10(np.asarray(d["power_spectra"][:args.n_train or None], dtype=np.float64) + 1e-30)
    J = (np.asarray(d["dlogPk_dtheta"][:args.n_train or None], dtype=np.float64)
         if args.mode == "sobolev" else np.zeros((len(th), 1, 1)))
    k_modes = np.asarray(d["k_modes"])
    names = ([str(x) for x in d["cosmo_params_names"]] if "cosmo_params_names" in d
             else list(COSMO_PARAM_NAMES))

    # split exactly as train.py / train_sobolev.py
    key = random.PRNGKey(args.seed)
    n = len(th); n_val = int(n * args.val_split); n_tr = n - n_val
    key, sk = random.split(key)
    mask = np.asarray(random.permutation(sk, jnp.array([True] * n_tr + [False] * n_val), independent=True))

    pca_mean, pca_V, unexplained = fit_pca(Y[mask], args.n_pca)
    C = (Y - pca_mean) @ pca_V.T                                  # coefficients, all rows
    recon_err = np.abs(10 ** ((C @ pca_V + pca_mean) - Y) - 1)
    print(f"PCA: {args.n_pca} components, unexplained variance {unexplained:.2e}, "
          f"truncation |ΔP/P| on training rows: median {np.median(recon_err):.1e} max {recon_err.max():.1e}",
          flush=True)

    # normalisation as train.py (statistics over all rows)
    pm, ps = jnp.asarray(th.mean(0)), jnp.asarray(th.std(0))
    fm, fs = jnp.asarray(C.mean(0)), jnp.asarray(C.std(0))
    f = make_model_fn(pm, ps, fm, fs, jnp.asarray(pca_mean), jnp.asarray(pca_V))

    jac_scale = 1.0
    if args.mode == "sobolev":
        col = np.sqrt(np.mean(J[mask] ** 2, axis=(0, 1))) + 1e-30
        jac_scale = jnp.asarray(np.exp(np.mean(np.log(col))) / col)   # α = 1, geo-mean normalised
    loss_fn, losses_all = make_losses(f, args.sobolev_lambda, jac_scale, args.mode)

    X_tr, Y_tr, J_tr = jnp.asarray(th[mask]), jnp.asarray(Y[mask]), jnp.asarray(J[mask])
    X_val, Y_val, J_val = jnp.asarray(th[~mask]), jnp.asarray(Y[~mask]), jnp.asarray(J[~mask])
    print(f"Train: {len(X_tr)}  Val: {len(X_val)}  mode={args.mode}  λ={args.sobolev_lambda}", flush=True)

    key, sk = random.split(key)
    weights, h_params = init_params(6, args.n_hidden, args.n_pca, sk, 1e-3, 1e-3, "normal")
    opt = optax.inject_hyperparams(optax.adam)(jnp.asarray(args.learning_rates[0]))
    state = opt.init((weights, h_params))

    @jit
    def step(params, state, Xb, Yb, Jb):
        loss, g = value_and_grad(lambda p: loss_fn(p[0], p[1], Xb, Yb, Jb))(params)
        upd, state = opt.update(g, state)
        return optax.apply_updates(params, upd), state, loss

    params = (weights, h_params)
    history = {"val_total": [], "val_fn": [], "val_deriv": [], "lr": []}
    for stage, (lr, bs, max_ep, patience) in enumerate(
            zip(args.learning_rates, args.batch_sizes, args.max_epochs, args.patience)):
        print(f"\nStage {stage + 1}/{len(args.learning_rates)}  lr={lr}", flush=True)
        state.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float64)
        best, stop = np.inf, 0
        with trange(max_ep) as t:
            for _ in t:
                key, sk = random.split(key)
                perm = random.permutation(sk, len(X_tr))
                Xs, Ys, Js = X_tr[perm], Y_tr[perm], J_tr[perm]
                for s in range(0, len(X_tr), bs):
                    params, state, _ = step(params, state, Xs[s:s + bs], Ys[s:s + bs], Js[s:s + bs])
                vt, vf, vd = (float(x) for x in jax.device_get(losses_all(params[0], params[1], X_val, Y_val, J_val)))
                for k_, v_ in zip(("val_total", "val_fn", "val_deriv", "lr"), (vt, vf, vd, lr)):
                    history[k_].append(v_)
                t.set_postfix(val=f"{vt:.5g}", fn=f"{vf:.5g}")
                if vt < best:
                    best, stop = vt, 0
                else:
                    stop += 1
                if stop >= patience:
                    break
        print(f"  best val_total={best:.6g}  final val_fn={vf:.6g}", flush=True)

    return dict(format="pca_v1", weights=params[0], h_params=params[1],
                param_mean=np.asarray(pm), param_std=np.asarray(ps),
                feat_mean=np.asarray(fm), feat_std=np.asarray(fs),
                pca_mean=pca_mean, pca_components=pca_V, n_pca=args.n_pca,
                unexplained_variance=unexplained, k_modes=k_modes, param_names=names,
                mode=args.mode, sobolev_lambda=args.sobolev_lambda, history=history)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["value", "sobolev"], default="value")
    p.add_argument("--n-pca", type=int, default=96)
    p.add_argument("--sobolev-lambda", type=float, default=3.0)
    p.add_argument("--n-train", type=int, default=0)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--n-hidden", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--learning-rates", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1024] * 5)
    p.add_argument("--max-epochs", type=int, nargs="+", default=[1000] * 5)
    p.add_argument("--patience", type=int, nargs="+", default=[100] * 5)
    a = p.parse_args()
    t0 = time.time()
    model = train(a)
    dt = time.time() - t0
    print(f"\nTotal training time: {dt:.1f}s", flush=True)
    model["train_seconds"] = dt
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "wb") as fo:
        pickle.dump(model, fo)
    print(f"Model saved → {a.output}")


if __name__ == "__main__":
    main()
