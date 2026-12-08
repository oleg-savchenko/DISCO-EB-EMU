#!/usr/bin/env python3
"""
emulator/train_full_sobolev.py — Combined θ-Jacobian + k-derivative Sobolev training.

Augments the standard RMSE/MSE value loss with BOTH derivative-matching terms
that exist separately elsewhere in this repo:
  L = L_fn + sobolev_lambda · L_theta_deriv + k_deriv_lambda · L_kderiv
where
  L_theta_deriv = RMSE/MSE(∂log10P/∂θ_emulator − ∂log10P/∂θ_true)   (emulator/train_sobolev.py)
  L_kderiv      = RMSE/MSE(d(target)/d(log10 k)_emulator − d(target)/d(log10 k)_true)  (emulator/train_k_sobolev.py)

L_theta_deriv is computed via vmap(jacfwd(forward)) over the network's 6
scalar cosmological inputs — the expensive part, same ~6x-per-step overhead
as train_sobolev.py. L_kderiv reuses the SAME forward-pass predictions
already computed for L_fn (no extra forward pass), applying the fixed
finite-difference operator D via a plain matmul — negligible extra cost.

Both terms can be independently disabled by setting their λ to 0.0, in which
case this script degrades functionally (not byte-identical) to the other
single-term script.

Requires `dlogPk_dtheta` in --data (same as train_sobolev.py); the
k-derivative term needs no extra data, since it's derived from
`power_spectra`/`k_modes`, always present.
"""

import argparse
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
from jax import jit, vmap, grad, value_and_grad, random
from jax.nn import sigmoid
import numpy as np
import optax
from sklearn.metrics import r2_score
from tqdm import trange

sys.path.insert(0, os.path.dirname(__file__))
from utils import plot_full_sobolev_training_curves, COSMO_PARAM_NAMES
from train_k_sobolev import build_k_deriv_operator

jax.config.update("jax_enable_x64", True)

# fallback names: utils.COSMO_PARAM_NAMES (the EH datasets store their own names)


# ── Activation ──────────────────────────────────────────────────────────────

def activation(x, alpha, beta):
    """CosmoPower learnable activation: (β + σ(αx)(1−β)) · x"""
    return jnp.multiply(
        jnp.add(beta, jnp.multiply(sigmoid(jnp.multiply(alpha, x)), jnp.subtract(1., beta))),
        x,
    )


# ── Forward pass ─────────────────────────────────────────────────────────────

def forward(weights, h_params, param_mean, param_std, feat_mean, feat_std, x,
            scalar_output_bias=False):
    """
    Single-sample forward pass.
    Returns output in training-target space (log10(P(k)) when --log-transform is on).
    scalar_output_bias=True reproduces jax_nn.py behaviour (b[-1] scalar bias).
    """
    h = (x - param_mean) / param_std
    for (W, b), (a, beta) in zip(weights[:-1], h_params):
        h = activation(jnp.dot(h, W.T) + b, a, beta)
    W_out, b_out = weights[-1]
    bias = b_out[-1] if scalar_output_bias else b_out
    raw = jnp.dot(h, W_out.T) + bias
    return raw * feat_std + feat_mean


def predict(weights, h_params, param_mean, param_std, feat_mean, feat_std,
            params_np, *, log_transform=False, scalar_output_bias=False):
    """Batch inference. Always returns linear P(k), undoing log transform if needed."""
    out = vmap(
        lambda x: forward(weights, h_params, param_mean, param_std, feat_mean, feat_std, x,
                          scalar_output_bias)
    )(jnp.asarray(params_np))
    if log_transform:
        out = 10.0 ** out
    return np.array(out)


# ── Loss functions ────────────────────────────────────────────────────────────

def make_full_sobolev_loss_fn(param_mean, param_std, feat_mean, feat_std,
                              loss_type, scalar_output_bias,
                              sobolev_lambda, jac_norm, jac_rms,
                              k_deriv_lambda, D):
    """
    Factory: returns (_loss, _losses_all) with BOTH derivative terms.

    _loss(weights, h_params, X, Y, J_true, dY_true) → scalar total loss (used for grad).
    _losses_all(...) → (total, L_fn, sobolev_lambda*L_theta_deriv, k_deriv_lambda*L_kderiv)
    (used for monitoring, no grad needed).

    J_true shape: (batch, N_k, n_params) — raw ∂log10P/∂θ Jacobians.
    dY_true shape: (batch, N_k) — D @ target, precomputed once in train().
    D shape: (N_k, N_k), the fixed k-derivative finite-difference operator.

    jac_norm chooses the scale by which the θ-derivative residual is weighted
    (--jac-norm) — identical semantics to train_sobolev.py:
      'none'        raw ∂log10P/∂θ; _jac_scale = 1.
      'feat_std'    J·param_std/feat_std (dimensionless, σ_P per σ_θ).
      'rms_column'  J/RMS_col(J_true), one scale per parameter (from jac_rms).
      'rms_kcolumn' J/RMS_samples(J_true), per (k, parameter).
    The k-derivative term has no analogous normalization option: all 420
    k-columns already live in the same homogeneous log-derivative units, so a
    single scalar k_deriv_lambda is the right amount of complexity (see
    emulator/train_k_sobolev.py's docstring/text_files/k_axis_sobolev.md for
    why per-column reweighting was deliberately not added there either).
    """
    def _fwd(weights, h_params, x):
        return forward(weights, h_params, param_mean, param_std,
                       feat_mean, feat_std, x, scalar_output_bias)

    if jac_norm in ('rms_column', 'rms_kcolumn'):
        _jac_scale = 1.0 / jnp.asarray(jac_rms)
    elif jac_norm == 'feat_std':
        _jac_scale = param_std / feat_std[:, None]
    else:
        _jac_scale = 1.0

    def _losses_all(weights, h_params, X, Y, J_true, dY_true):
        preds = vmap(lambda x: _fwd(weights, h_params, x))(X)
        sq_fn = jnp.mean((preds - Y) ** 2)
        L_fn  = jnp.sqrt(sq_fn) if loss_type == "rmse" else sq_fn

        J_pred = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X)
        sq_td  = jnp.mean(((J_pred - J_true) * _jac_scale) ** 2)
        L_theta_deriv = jnp.sqrt(sq_td) if loss_type == "rmse" else sq_td

        dpred  = preds @ D.T
        sq_kd  = jnp.mean((dpred - dY_true) ** 2)
        L_kderiv = jnp.sqrt(sq_kd) if loss_type == "rmse" else sq_kd

        total = L_fn + sobolev_lambda * L_theta_deriv + k_deriv_lambda * L_kderiv
        return total, L_fn, sobolev_lambda * L_theta_deriv, k_deriv_lambda * L_kderiv

    def _loss(weights, h_params, X, Y, J_true, dY_true):
        total, _, _, _ = _losses_all(weights, h_params, X, Y, J_true, dY_true)
        return total

    return _loss, _losses_all


# ── Initialisation ────────────────────────────────────────────────────────────

def init_params(n_params, n_hidden, n_modes, key, weight_scale, alpha_scale, beta_init):
    """Return (weights [(W,b),...], h_params [(alpha,beta),...])."""
    arch = [n_params] + list(n_hidden) + [n_modes]
    weights, h_params = [], []
    for i in range(len(arch) - 1):
        key, sk = random.split(key)
        W = random.normal(sk, [arch[i + 1], arch[i]]) * weight_scale
        b = jnp.zeros(arch[i + 1])
        weights.append([W, b])
    for i in range(len(arch) - 2):
        key, ska = random.split(key)
        key, skb = random.split(key)
        alpha = random.normal(ska, [arch[i + 1]]) * alpha_scale
        beta = (
            random.uniform(skb, [arch[i + 1]])
            if beta_init == "uniform"
            else random.normal(skb, [arch[i + 1]]) * alpha_scale
        )
        h_params.append([alpha, beta])
    return weights, h_params


# ── Training ──────────────────────────────────────────────────────────────────

def train(params_np, spectra_np, jacs_np, k_modes, args):
    """Multi-stage combined Sobolev training. Returns (weights, h_params, norm_stats, history)."""
    key = random.PRNGKey(args.seed)

    params_jnp = jnp.asarray(params_np, dtype=jnp.float64)
    if args.log_transform:
        targets_raw = np.log10(np.array(spectra_np, dtype=np.float64) + 1e-30)
    else:
        targets_raw = np.array(spectra_np, dtype=np.float64)
    targets_jnp = jnp.asarray(targets_raw)
    jacs_jnp    = jnp.asarray(jacs_np, dtype=jnp.float64)   # (N, N_k, n_params)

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

    # Fixed train / val split — identical mask applied to params, spectra,
    # θ-Jacobians, and k-derivative targets
    n       = params_jnp.shape[0]
    n_val   = int(n * args.val_split)
    n_train = n - n_val
    key, sk = random.split(key)
    mask = random.permutation(
        sk, jnp.array([True] * n_train + [False] * n_val), independent=True
    )
    X_tr,  Y_tr,  J_tr,  dY_tr  = params_jnp[mask],  targets_jnp[mask],  jacs_jnp[mask],  dY_true_full[mask]
    X_val, Y_val, J_val, dY_val = params_jnp[~mask], targets_jnp[~mask], jacs_jnp[~mask], dY_true_full[~mask]
    print(f"Train: {X_tr.shape[0]}  Val: {X_val.shape[0]}")

    # Data-driven θ-Jacobian scale for --jac-norm rms_*, computed from the
    # TRAINING Jacobians only (no validation leakage) — identical to
    # train_sobolev.py.
    jac_rms = None
    if args.jac_norm == 'rms_column':
        jac_rms = jnp.sqrt(jnp.mean(J_tr ** 2, axis=(0, 1))) + 1e-30
    elif args.jac_norm == 'rms_kcolumn':
        jac_rms = jnp.sqrt(jnp.mean(J_tr ** 2, axis=0)) + 1e-30
    if jac_rms is not None:
        with np.printoptions(precision=3):
            print(f"jac-norm={args.jac_norm}: column RMS(J_true) = "
                  f"{np.array(jnp.sqrt(jnp.mean(J_tr ** 2, axis=(0, 1))))}")

    # Initialise network
    key, sk = random.split(key)
    weights, h_params = init_params(
        params_jnp.shape[1], args.n_hidden, targets_jnp.shape[1], sk,
        args.weight_init_scale, args.alpha_init_scale, args.beta_init,
    )

    # Loss functions (normalization stats baked in as compile-time constants)
    loss_fn, losses_all_fn = make_full_sobolev_loss_fn(
        param_mean, param_std, feat_mean, feat_std,
        args.loss, args.scalar_output_bias,
        args.sobolev_lambda, args.jac_norm, jac_rms,
        args.k_deriv_lambda, D,
    )
    val_losses_all = jit(losses_all_fn)

    opt         = optax.inject_hyperparams(optax.adam)(args.learning_rates[0])
    opt_state_w = opt.init(weights)
    opt_state_h = opt.init(h_params)

    if args.joint_optimizer:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, J_b, dY_b):
            loss_val, (gw, gh) = value_and_grad(loss_fn, argnums=(0, 1))(
                weights, h_params, X_b, Y_b, J_b, dY_b
            )
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val
    else:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, J_b, dY_b):
            loss_val, gw = value_and_grad(loss_fn, argnums=0)(weights, h_params, X_b, Y_b, J_b, dY_b)
            gh           = grad(loss_fn,            argnums=1)(weights, h_params, X_b, Y_b, J_b, dY_b)
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val

    history = {
        'train_loss':             [],
        'train_loss_fn':          [],
        'train_loss_theta_deriv': [],
        'train_loss_kderiv':      [],
        'val_loss':                [],
        'val_loss_fn':             [],
        'val_loss_theta_deriv':    [],
        'val_loss_kderiv':         [],
        'lr':                      [],
    }

    n_stages = len(args.learning_rates)
    for stage, (lr, bs, max_ep, patience) in enumerate(
        zip(args.learning_rates, args.batch_sizes, args.max_epochs, args.patience)
    ):
        print(f"\nStage {stage + 1}/{n_stages}  lr={lr}  batch_size={bs}  "
              f"sobolev_lambda={args.sobolev_lambda}  k_deriv_lambda={args.k_deriv_lambda}",
              flush=True)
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
                J_sh  = J_tr[perm]
                dY_sh = dY_tr[perm]

                batch_losses = []
                for start in range(0, n_tr, bs):
                    X_b  = X_sh[start : start + bs]
                    Y_b  = Y_sh[start : start + bs]
                    J_b  = J_sh[start : start + bs]
                    dY_b = dY_sh[start : start + bs]
                    weights, h_params, opt_state_w, opt_state_h, batch_loss = update_step(
                        weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, J_b, dY_b
                    )
                    batch_losses.append(float(batch_loss))

                # Full-validation monitoring (once per epoch, no grad)
                val_total, val_fn, val_td, val_kd = val_losses_all(
                    weights, h_params, X_val, Y_val, J_val, dY_val
                )
                tr_total, tr_fn, tr_td, tr_kd = losses_all_fn(
                    weights, h_params, X_tr[:bs], Y_tr[:bs], J_tr[:bs], dY_tr[:bs]
                )

                history['train_loss'].append(float(np.mean(batch_losses)))
                history['train_loss_fn'].append(float(tr_fn))
                history['train_loss_theta_deriv'].append(float(tr_td))
                history['train_loss_kderiv'].append(float(tr_kd))
                history['val_loss'].append(float(val_total))
                history['val_loss_fn'].append(float(val_fn))
                history['val_loss_theta_deriv'].append(float(val_td))
                history['val_loss_kderiv'].append(float(val_kd))
                history['lr'].append(lr)

                t.set_postfix(val=f"{float(val_total):.5f}",
                              fn=f"{float(val_fn):.5f}",
                              td=f"{float(val_td):.5f}",
                              kd=f"{float(val_kd):.5f}")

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


# ── Save / load ───────────────────────────────────────────────────────────────

def save_model(weights, h_params, norm_stats, k_modes, param_names, filename):
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    payload = (
        weights, h_params,
        norm_stats["param_mean"], norm_stats["param_std"],
        norm_stats["feat_mean"],  norm_stats["feat_std"],
        len(param_names), param_names,
        len(k_modes), np.asarray(k_modes),
        norm_stats["log_transform"],
        norm_stats["scalar_output_bias"],
    )
    path = filename if filename.endswith(".pkl") else filename + ".pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Model saved → {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Combined Sobolev training: P(k) emulator with BOTH "
                     "θ-Jacobian and k-derivative matching losses.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # I/O
    p.add_argument("--data",   default="./emulator/training_data/training_data_10k.npz",
                   help="Input .npz; must contain dlogPk_dtheta")
    p.add_argument("--output", default="./emulator/runs/model_full_sobolev.pkl")
    # θ-Jacobian Sobolev
    p.add_argument("--sobolev-lambda", type=float, default=1.0, metavar="LAM",
                   help="Weight λ_θ for the θ-Jacobian derivative loss term")
    p.add_argument("--jac-norm",
                   choices=["none", "feat_std", "rms_column", "rms_kcolumn"],
                   default="none",
                   help="Scale by which the θ-derivative-loss residual is "
                        "weighted. 'none': raw ∂log10P/∂θ. 'feat_std': "
                        "J·param_std/feat_std (dimensionless, σ_P per σ_θ; "
                        "depends on the LHS box). 'rms_column': J/RMS_col(J_true) "
                        "(dimensionless, box-independent; one scale per "
                        "parameter). 'rms_kcolumn': per (k, parameter) — "
                        "over-weights Jacobian zero crossings.")
    # k-derivative Sobolev
    p.add_argument("--k-deriv-lambda", type=float, default=1.0, metavar="LAM",
                   help="Weight λ_k for the d(log10 P)/d(log10 k) matching term")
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
    if "dlogPk_dtheta" not in data:
        raise SystemExit(
            "ERROR: 'dlogPk_dtheta' key not found in dataset.\n"
            "Re-generate with Jacobians enabled in generate_training_data.py "
            "(or generate_jacobians_fast.py) — train_full_sobolev.py always "
            "supervises θ-Jacobians."
        )
    jacs_np = data["dlogPk_dtheta"]   # (N, N_k, n_params)

    if args.n_train > 0:
        params_np  = params_np[:args.n_train]
        spectra_np = spectra_np[:args.n_train]
        jacs_np    = jacs_np[:args.n_train]
        print(f"  subsetting to first {args.n_train} samples")

    param_names = ([str(x) for x in data["cosmo_params_names"]]
                   if "cosmo_params_names" in data else list(COSMO_PARAM_NAMES))

    print(f"  {params_np.shape[0]} cosmologies × {k_modes.shape[0]} k-modes × "
          f"{jacs_np.shape[2]} params")
    print(f"  loss={args.loss}  log_transform={args.log_transform}  "
          f"n_hidden={args.n_hidden}  stages={len(args.learning_rates)}  "
          f"sobolev_lambda={args.sobolev_lambda}  jac_norm={args.jac_norm}  "
          f"k_deriv_lambda={args.k_deriv_lambda}  k_deriv_order={args.k_deriv_order}")

    t0 = time.time()
    weights, h_params, norm_stats, history = train(params_np, spectra_np, jacs_np, k_modes, args)
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)

    save_model(weights, h_params, norm_stats, k_modes, param_names, args.output)

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_full_sobolev_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        train_time_seconds=train_time,
        title=f'train_full_sobolev.py — {os.path.basename(stem)}  '
              f'λ_θ={args.sobolev_lambda}  λ_k={args.k_deriv_lambda}',
    )


if __name__ == "__main__":
    main()
