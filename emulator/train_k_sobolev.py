#!/usr/bin/env python3
"""
emulator/train_k_sobolev.py — Sobolev training against the k-axis (shape) derivative.

Augments the standard RMSE/MSE value loss with a derivative-matching term
along the k-grid itself (not w.r.t. cosmological parameters):
  L = L_fn + λ · L_kderiv
where L_kderiv = RMSE/MSE(d(target)/d(log10 k)_emulator − d(target)/d(log10 k)_true),
and "target" is log10 P(k) (default) or linear P(k) if --no-log-transform.

This differs fundamentally from emulator/train_sobolev.py, which supervises
∂log10P/∂θ_cosmo via jax.jacfwd through the network's 6 scalar inputs. Here k
is a fixed *output* axis (the network emits the whole 420-point P(k) vector at
once) — there is no network input to differentiate through, so jacfwd does
not apply. Instead, since k_modes is a shared grid, perfectly uniform in
log10(k) for every cosmology, the k-derivative is computed with a fixed
linear finite-difference operator D (built once from k_modes: 2nd-order
central differences in the interior, 2nd-order one-sided at the two edges
by default; --k-deriv-order 4 switches the interior to a 4th-order 5-point
central stencil, still falling back to 2nd-order near the two edges).
D is applied to the true target curves once (before training) and to the
network's own predicted curves inside the loss via a plain matmul — fully
differentiable, no jacfwd, no extra backward-pass cost class above ordinary
value training.

This also means no Jacobian training data is required: unlike
train_sobolev.py (which needs dlogPk_dtheta), this script only reads
cosmo_params_samples, power_spectra, k_modes — present in every existing
training .npz.

Network math (forward/init_params/PARAM_NAMES/save_model) is imported
directly from emulator/train.py to keep a single source of truth; the
resulting .pkl uses the exact same format and is loadable by evaluate.py
unchanged.
"""

import argparse
import os
import sys
import time

import jax
import jax.numpy as jnp
from jax import jit, vmap, grad, value_and_grad, random
import numpy as np
import optax
from sklearn.metrics import r2_score
from tqdm import trange

sys.path.insert(0, os.path.dirname(__file__))
from utils import plot_sobolev_training_curves
from train import forward, init_params, predict, PARAM_NAMES, save_model

jax.config.update("jax_enable_x64", True)


# ── k-derivative operator ────────────────────────────────────────────────────

def build_k_deriv_operator(k_modes, order=2):
    """
    Fixed (N_k, N_k) linear operator D such that D @ y ≈ d(y)/d(log10 k) for
    y sampled on the log10-uniform k_modes grid.

    order=2 (default): 2nd-order central differences in the interior,
        2nd-order one-sided differences at the two edges.
    order=4: 4th-order 5-point central stencil in the interior
        (f' ≈ (-f_{i+2} + 8f_{i+1} - 8f_{i-1} + f_{i-2}) / (12h)), falling
        back to 2nd-order central differences one point in from each edge
        and 2nd-order one-sided differences at the two outermost points
        (insufficient neighbors there for the 5-point stencil).
    """
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order}")
    logk = np.log10(np.asarray(k_modes, dtype=np.float64))
    spacing = np.diff(logk)
    h = spacing[0]
    if not np.allclose(spacing, h, rtol=1e-6):
        raise ValueError("k_modes must be uniformly spaced in log10(k)")
    n_k = logk.shape[0]
    if order == 4 and n_k < 5:
        raise ValueError("order=4 requires at least 5 k-modes")
    D = np.zeros((n_k, n_k), dtype=np.float64)

    # 2nd-order one-sided differences at the two outermost points -- used
    # regardless of `order`, since there aren't enough neighbors there for
    # anything higher-order without extrapolating past the grid.
    D[0, 0], D[0, 1], D[0, 2] = -3.0 / (2.0 * h), 4.0 / (2.0 * h), -1.0 / (2.0 * h)
    D[-1, -1], D[-1, -2], D[-1, -3] = 3.0 / (2.0 * h), -4.0 / (2.0 * h), 1.0 / (2.0 * h)

    if order == 2:
        idx = np.arange(1, n_k - 1)
        D[idx, idx - 1] = -1.0 / (2.0 * h)
        D[idx, idx + 1] = 1.0 / (2.0 * h)
    else:
        # 2nd-order central one point in from each edge -- only 1 neighbor on
        # each side is guaranteed there, not the 2 the 5-point stencil needs.
        D[1, 0], D[1, 2] = -1.0 / (2.0 * h), 1.0 / (2.0 * h)
        D[-2, -3], D[-2, -1] = -1.0 / (2.0 * h), 1.0 / (2.0 * h)
        # 4th-order 5-point central stencil in the strict interior.
        idx = np.arange(2, n_k - 2)
        D[idx, idx - 2] = 1.0 / (12.0 * h)
        D[idx, idx - 1] = -8.0 / (12.0 * h)
        D[idx, idx + 1] = 8.0 / (12.0 * h)
        D[idx, idx + 2] = -1.0 / (12.0 * h)

    return D


# ── Loss functions ────────────────────────────────────────────────────────────

def make_k_sobolev_loss_fn(param_mean, param_std, feat_mean, feat_std,
                            loss_type, scalar_output_bias, lam, D):
    """
    Factory: returns (_loss, _losses_all) with a k-axis derivative term.

    _loss(weights, h_params, X, Y, dY_true) -> scalar total loss (used for grad).
    _losses_all(...) -> (total, L_fn, lam*L_kderiv) (used for monitoring).

    dY_true shape: (batch, N_k) — D @ target, precomputed once in train().
    D shape: (N_k, N_k), the fixed finite-difference operator; applied to the
    network's own predictions as `preds @ D.T` (a plain differentiable
    matmul — no jacfwd required, since k is not a network input).
    """
    def _fwd(weights, h_params, x):
        return forward(weights, h_params, param_mean, param_std,
                       feat_mean, feat_std, x, scalar_output_bias)

    def _losses_all(weights, h_params, X, Y, dY_true):
        preds = vmap(lambda x: _fwd(weights, h_params, x))(X)
        sq_fn = jnp.mean((preds - Y) ** 2)
        L_fn  = jnp.sqrt(sq_fn) if loss_type == "rmse" else sq_fn

        dpred   = preds @ D.T
        sq_d    = jnp.mean((dpred - dY_true) ** 2)
        L_deriv = jnp.sqrt(sq_d) if loss_type == "rmse" else sq_d

        return L_fn + lam * L_deriv, L_fn, lam * L_deriv

    def _loss(weights, h_params, X, Y, dY_true):
        total, _, _ = _losses_all(weights, h_params, X, Y, dY_true)
        return total

    return _loss, _losses_all


# ── Training ──────────────────────────────────────────────────────────────────

def train(params_np, spectra_np, k_modes, args):
    """Multi-stage k-Sobolev training. Returns (weights, h_params, norm_stats, history)."""
    key = random.PRNGKey(args.seed)

    params_jnp = jnp.asarray(params_np, dtype=jnp.float64)
    if args.log_transform:
        targets_raw = np.log10(np.array(spectra_np, dtype=np.float64) + 1e-30)
    else:
        targets_raw = np.array(spectra_np, dtype=np.float64)
    targets_jnp = jnp.asarray(targets_raw)

    D_np = build_k_deriv_operator(k_modes, order=args.k_deriv_order)
    D = jnp.asarray(D_np)

    # Sanity check: any finite-difference operator of this order is exact on
    # an affine function, so D @ (n*log10(k) + c) should recover n everywhere,
    # interior and edges alike, to machine precision.
    logk = np.log10(np.asarray(k_modes, dtype=np.float64))
    n_test = 0.965
    check = D_np @ (n_test * logk + 3.14159)
    max_err = np.max(np.abs(check - n_test))
    print(f"D sanity check (order={args.k_deriv_order}, synthetic power law n={n_test}): "
          f"max|D@y - n| = {max_err:.3e}")

    dY_true_full = targets_jnp @ D.T   # (N, N_k) — computed once, no network involved

    param_mean = jnp.mean(params_jnp, axis=0)
    param_std  = jnp.std(params_jnp,  axis=0)
    feat_mean  = jnp.mean(targets_jnp, axis=0)
    feat_std   = jnp.std(targets_jnp,  axis=0)

    # Fixed train / val split — identical mask applied to params, spectra, and k-derivative targets
    n       = params_jnp.shape[0]
    n_val   = int(n * args.val_split)
    n_train = n - n_val
    key, sk = random.split(key)
    mask = random.permutation(
        sk, jnp.array([True] * n_train + [False] * n_val), independent=True
    )
    X_tr,  Y_tr,  dY_tr  = params_jnp[mask],  targets_jnp[mask],  dY_true_full[mask]
    X_val, Y_val, dY_val = params_jnp[~mask], targets_jnp[~mask], dY_true_full[~mask]
    print(f"Train: {X_tr.shape[0]}  Val: {X_val.shape[0]}")

    key, sk = random.split(key)
    weights, h_params = init_params(
        params_jnp.shape[1], args.n_hidden, targets_jnp.shape[1], sk,
        args.weight_init_scale, args.alpha_init_scale, args.beta_init,
    )

    loss_fn, losses_all_fn = make_k_sobolev_loss_fn(
        param_mean, param_std, feat_mean, feat_std,
        args.loss, args.scalar_output_bias, args.k_deriv_lambda, D,
    )
    val_losses_all = jit(losses_all_fn)

    opt         = optax.inject_hyperparams(optax.adam)(args.learning_rates[0])
    opt_state_w = opt.init(weights)
    opt_state_h = opt.init(h_params)

    if args.joint_optimizer:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, dY_b):
            loss_val, (gw, gh) = value_and_grad(loss_fn, argnums=(0, 1))(
                weights, h_params, X_b, Y_b, dY_b
            )
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val
    else:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, dY_b):
            loss_val, gw = value_and_grad(loss_fn, argnums=0)(weights, h_params, X_b, Y_b, dY_b)
            gh           = grad(loss_fn,            argnums=1)(weights, h_params, X_b, Y_b, dY_b)
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val

    history = {
        'train_loss':       [],
        'train_loss_fn':    [],
        'train_loss_deriv': [],
        'val_loss':         [],
        'val_loss_fn':      [],
        'val_loss_deriv':   [],
        'lr':               [],
    }

    n_stages = len(args.learning_rates)
    for stage, (lr, bs, max_ep, patience) in enumerate(
        zip(args.learning_rates, args.batch_sizes, args.max_epochs, args.patience)
    ):
        print(f"\nStage {stage + 1}/{n_stages}  lr={lr}  batch_size={bs}  "
              f"k_deriv_lambda={args.k_deriv_lambda}", flush=True)
        opt_state_w.hyperparams["learning_rate"] = lr
        opt_state_h.hyperparams["learning_rate"] = lr

        n_tr       = X_tr.shape[0]
        best_val   = np.inf
        stop_count = 0

        with trange(max_ep) as t:
            for epoch in t:
                key, sk = random.split(key)
                perm  = random.permutation(sk, n_tr)
                X_sh  = X_tr[perm]
                Y_sh  = Y_tr[perm]
                dY_sh = dY_tr[perm]

                batch_losses = []
                for start in range(0, n_tr, bs):
                    X_b  = X_sh[start : start + bs]
                    Y_b  = Y_sh[start : start + bs]
                    dY_b = dY_sh[start : start + bs]
                    weights, h_params, opt_state_w, opt_state_h, batch_loss = update_step(
                        weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, dY_b
                    )
                    batch_losses.append(float(batch_loss))

                # Full-validation monitoring (once per epoch, no grad)
                val_total, val_fn, val_deriv = val_losses_all(
                    weights, h_params, X_val, Y_val, dY_val
                )
                tr_total, tr_fn, tr_deriv = losses_all_fn(
                    weights, h_params, X_tr[:bs], Y_tr[:bs], dY_tr[:bs]
                )

                history['train_loss'].append(float(np.mean(batch_losses)))
                history['train_loss_fn'].append(float(tr_fn))
                history['train_loss_deriv'].append(float(tr_deriv))
                history['val_loss'].append(float(val_total))
                history['val_loss_fn'].append(float(val_fn))
                history['val_loss_deriv'].append(float(val_deriv))
                history['lr'].append(lr)

                t.set_postfix(val=f"{float(val_total):.5f}",
                              fn=f"{float(val_fn):.5f}",
                              d=f"{float(val_deriv):.5f}")

                if float(val_total) < best_val:
                    best_val   = float(val_total)
                    stop_count = 0
                else:
                    stop_count += 1
                if stop_count >= patience:
                    break

        # End-of-stage diagnostics in linear P(k) space
        val_preds_lin = predict(
            weights, h_params, param_mean, param_std, feat_mean, feat_std,
            np.array(X_val), log_transform=args.log_transform,
            scalar_output_bias=args.scalar_output_bias,
        )
        Y_val_lin = 10.0 ** np.array(Y_val) if args.log_transform else np.array(Y_val)
        r2 = r2_score(Y_val_lin, val_preds_lin)
        print(f"  val_total={best_val:.6f}  R²={r2:.6f}")

    norm_stats = {
        "param_mean":         np.array(param_mean),
        "param_std":          np.array(param_std),
        "feat_mean":          np.array(feat_mean),
        "feat_std":           np.array(feat_std),
        "log_transform":      args.log_transform,
        "scalar_output_bias": args.scalar_output_bias,
    }
    return weights, h_params, norm_stats, history


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="k-axis Sobolev training: P(k) emulator with a "
                     "d(log10 P)/d(log10 k) shape-derivative-matching loss.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # I/O
    p.add_argument("--data",   default="./emulator/training_data/training_data_10k.npz",
                   help="Input .npz; only needs cosmo_params_samples/power_spectra/k_modes "
                        "(no Jacobian data required)")
    p.add_argument("--output", default="./emulator/runs/model_k_sobolev.pkl")
    # k-Sobolev
    p.add_argument("--k-deriv-lambda", type=float, default=1.0, metavar="LAM",
                   help="Weight λ for the d(log10 P)/d(log10 k) matching term")
    p.add_argument("--k-deriv-order", type=int, choices=[2, 4], default=2, metavar="N",
                   help="Finite-difference order for the k-derivative operator: "
                        "2 (3-point central/one-sided, default) or 4 (5-point "
                        "central stencil in the interior, falling back to "
                        "2nd-order near the two edges)")
    # Architecture
    p.add_argument("--n-hidden", type=int, nargs="+", default=[512, 512, 512], metavar="N")
    # Per-stage schedule
    p.add_argument("--learning-rates", type=float, nargs="+",
                   default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6], metavar="LR")
    p.add_argument("--batch-sizes",    type=int,   nargs="+",
                   default=[1024, 1024, 1024, 1024, 1024],  metavar="B")
    p.add_argument("--max-epochs",     type=int,   nargs="+",
                   default=[1000, 1000, 1000, 1000, 1000],  metavar="E")
    p.add_argument("--patience",       type=int,   nargs="+",
                   default=[100,  100,  100,  100,  100],   metavar="P")
    p.add_argument("--n-train", type=int, default=0, metavar="N",
                   help="Use only the first N samples for training (0 = all)")
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed",      type=int,   default=5)
    # Experimental flags
    p.add_argument("--loss", choices=["rmse", "mse"], default="rmse")
    p.add_argument("--no-log-transform", dest="log_transform", action="store_false",
                   help="Disable log10(Pk) transform (default: enabled)")
    p.set_defaults(log_transform=True)
    p.add_argument("--weight-init-scale", type=float, default=1e-3, metavar="S")
    p.add_argument("--alpha-init-scale",  type=float, default=1e-3, metavar="S")
    p.add_argument("--beta-init", choices=["normal", "uniform"], default="normal")
    p.add_argument("--no-joint-optimizer", dest="joint_optimizer", action="store_false",
                   help="Use two separate Adam states for weights and h_params (default: joint)")
    p.set_defaults(joint_optimizer=True)
    p.add_argument("--scalar-output-bias", action="store_true")
    return p


def main():
    args = build_parser().parse_args()

    lengths = {
        "--learning-rates": len(args.learning_rates),
        "--batch-sizes":    len(args.batch_sizes),
        "--max-epochs":     len(args.max_epochs),
        "--patience":       len(args.patience),
    }
    if len(set(lengths.values())) != 1:
        raise SystemExit(f"Per-stage lists must have equal length. Got: {lengths}")

    print(f"Loading {args.data} ...", flush=True)
    data       = np.load(args.data)
    params_np  = data["cosmo_params_samples"]
    spectra_np = data["power_spectra"]
    k_modes    = data["k_modes"]
    if args.n_train > 0:
        params_np  = params_np[:args.n_train]
        spectra_np = spectra_np[:args.n_train]
        print(f"  subsetting to first {args.n_train} samples")
    print(f"  {params_np.shape[0]} cosmologies × {k_modes.shape[0]} k-modes")
    print(f"  loss={args.loss}  log_transform={args.log_transform}  "
          f"n_hidden={args.n_hidden}  stages={len(args.learning_rates)}  "
          f"k_deriv_lambda={args.k_deriv_lambda}  k_deriv_order={args.k_deriv_order}")

    t0 = time.time()
    weights, h_params, norm_stats, history = train(params_np, spectra_np, k_modes, args)
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)

    save_model(weights, h_params, norm_stats, k_modes, PARAM_NAMES, args.output)

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_sobolev_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        train_time_seconds=train_time,
        title=f'train_k_sobolev.py — {os.path.basename(stem)}  λ={args.k_deriv_lambda}',
    )


if __name__ == "__main__":
    main()
