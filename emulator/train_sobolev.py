#!/usr/bin/env python3
"""
emulator/train_sobolev.py — Sobolev training for the P(k) emulator.

Augments the standard RMSE/MSE loss with a derivative-matching term:
  L = L_fn + λ · L_deriv
where L_deriv = RMSE/MSE(∂log10P/∂θ_emulator − ∂log10P/∂θ_true).

The derivative loss forces the emulator's Jacobians to match the training data,
enabling accurate gradient-based inference (HMC, Fisher forecasts).

NOTE: each training step runs vmap(jacfwd(forward)) inside the backward pass,
making each step ~5× more expensive than standard training. Reduce --batch-sizes
if GPU memory is a concern.

The derivative term compares the network's d(output)/dθ with dlogPk_dtheta, which is
∂log10P/∂θ, so it requires the log10 target (--no-log-transform is refused).
--no-joint-optimizer gives a bit-identical model (Adam is elementwise); it only costs a
second backward pass.

Default data: emulator/training_data/training_data_10k.npz (contains dlogPk_dtheta).
To use DISCO-EB data, run generate_training_data.py with Jacobians enabled first.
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
from utils import plot_sobolev_training_curves, COSMO_PARAM_NAMES

jax.config.update("jax_enable_x64", True)

# fallback when the npz has no cosmo_params_names (the EH datasets store their own names)
PARAM_NAMES = COSMO_PARAM_NAMES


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

def make_sobolev_loss_fn(param_mean, param_std, feat_mean, feat_std,
                         loss_type, scalar_output_bias, lam, jac_norm="none",
                         jac_rms=None, deriv_agg="pooled"):
    """
    Factory: returns (_loss, _losses_all) with derivative term.

    _loss(weights, h_params, X, Y, J_true) → scalar total loss (used for grad).
    _losses_all(...)  → (total, L_fn, lam*L_deriv) (used for monitoring, no grad needed).

    J_true shape: (batch, N_k, n_params) — raw ∂log10P/∂θ Jacobians.

    jac_norm chooses the scale by which the derivative residual is weighted
    (--jac-norm):
      'none'        raw ∂log10P/∂θ (original behaviour); _jac_scale = 1.
      'feat_std'    fully normalised Jacobian J·param_std/feat_std
                    (dimensionless, σ_P per σ_θ). Dividing by feat_std mirrors
                    the standard P(k) loss weighting; multiplying by param_std
                    equalises parameter contributions per 1-σ of the LHS box.
      'rms_column'  data-driven: J / RMS_col(J_true), one scale per parameter
                    (from jac_rms). Dimensionless and reparametrisation-
                    invariant like feat_std, but weights each column by the RMS
                    of J_true itself rather than by the LHS sampling width, so
                    the objective is independent of the sampling design.
      'rms_kcolumn' data-driven per-(k, column): J / RMS_samples(J_true).
                    Warning: over-weights k-modes where J_true crosses zero.
      'power'       tempered column whitening: J * (RMS_col / geo-mean RMS_col)^(-alpha);
                    alpha = 0 is 'none', alpha = 1 is 'rms_column' up to one constant.
    For the rms_* and power modes jac_rms carries the precomputed scale array (shape
    (n_params,) or (N_k, n_params)); it is None otherwise.

    deriv_agg chooses how the terms are combined:
      'pooled'  L = RMSE_fn + lam * RMSE over all columns (original behaviour)
      'logsum'  L = log RMSE_fn + lam * mean_i log RMSE_i, one RMSE per Jacobian column.
                Scale-free: column units and jac_norm drop out, each term's gradient is
                normalised by its own MSE, so a 2x improvement counts the same in every
                column. lam weighs the value term against the average column.
                _losses_all then reports exp(L), RMSE_fn and the geometric-mean column RMSE.
    """
    def _fwd(weights, h_params, x):
        return forward(weights, h_params, param_mean, param_std,
                       feat_mean, feat_std, x, scalar_output_bias)

    # Jacobian scale factor — broadcasts against (N_k, n_params), baked in as a
    # compile-time constant so XLA folds it into the graph with no runtime cost.
    if jac_norm in ('rms_column', 'rms_kcolumn', 'power'):
        # (n_params,) or (N_k, n_params); RMS(J_true) precomputed in train()
        _jac_scale = 1.0 / jnp.asarray(jac_rms)
    elif jac_norm == 'feat_std':
        # shape (N_k, 1) / (N_k, 1) * (n_params,) → (N_k, n_params)
        _jac_scale = param_std / feat_std[:, None]
    else:
        _jac_scale = 1.0   # no rescaling; raw ∂log10P/∂θ units

    def _logsum_parts(weights, h_params, X, Y, J_true):
        preds  = vmap(lambda x: _fwd(weights, h_params, x))(X)
        J_pred = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X)
        rmse_fn = jnp.sqrt(jnp.mean((preds - Y) ** 2))
        rmse_i  = jnp.sqrt(jnp.mean(((J_pred - J_true) * _jac_scale) ** 2, axis=(0, 1)))
        log_total = jnp.log(rmse_fn) + lam * jnp.mean(jnp.log(rmse_i))
        return log_total, rmse_fn, jnp.exp(jnp.mean(jnp.log(rmse_i)))

    def _loss(weights, h_params, X, Y, J_true):
        if deriv_agg == "logsum":
            return _logsum_parts(weights, h_params, X, Y, J_true)[0]
        preds = vmap(lambda x: _fwd(weights, h_params, x))(X)
        sq_fn = jnp.mean((preds - Y) ** 2)
        L_fn  = jnp.sqrt(sq_fn) if loss_type == "rmse" else sq_fn

        J_pred  = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X)
        sq_d    = jnp.mean(((J_pred - J_true) * _jac_scale) ** 2)
        L_deriv = jnp.sqrt(sq_d) if loss_type == "rmse" else sq_d

        return L_fn + lam * L_deriv

    def _losses_all(weights, h_params, X, Y, J_true):
        if deriv_agg == "logsum":
            log_total, rmse_fn, geo = _logsum_parts(weights, h_params, X, Y, J_true)
            return jnp.exp(log_total), rmse_fn, geo
        preds = vmap(lambda x: _fwd(weights, h_params, x))(X)
        sq_fn = jnp.mean((preds - Y) ** 2)
        L_fn  = jnp.sqrt(sq_fn) if loss_type == "rmse" else sq_fn

        J_pred  = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X)
        sq_d    = jnp.mean(((J_pred - J_true) * _jac_scale) ** 2)
        L_deriv = jnp.sqrt(sq_d) if loss_type == "rmse" else sq_d

        return L_fn + lam * L_deriv, L_fn, lam * L_deriv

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

def train(params_np, spectra_np, jacs_np, args):
    """Multi-stage Sobolev training. Returns (weights, h_params, norm_stats, history)."""
    key = random.PRNGKey(args.seed)

    params_jnp = jnp.asarray(params_np, dtype=jnp.float64)
    if args.log_transform:
        targets_raw = np.log10(np.array(spectra_np, dtype=np.float64) + 1e-30)
    else:
        targets_raw = np.array(spectra_np, dtype=np.float64)
    targets_jnp = jnp.asarray(targets_raw)
    jacs_jnp    = jnp.asarray(jacs_np, dtype=jnp.float64)   # (N, N_k, n_params)

    param_mean = jnp.mean(params_jnp, axis=0)
    param_std  = jnp.std(params_jnp,  axis=0)
    feat_mean  = jnp.mean(targets_jnp, axis=0)
    feat_std   = jnp.std(targets_jnp,  axis=0)

    # Fixed train / val split — identical mask applied to params, spectra, and Jacobians
    n       = params_jnp.shape[0]
    n_val   = int(n * args.val_split)
    n_train = n - n_val
    key, sk = random.split(key)
    mask = random.permutation(
        sk, jnp.array([True] * n_train + [False] * n_val), independent=True
    )
    X_tr,  Y_tr,  J_tr  = params_jnp[mask],  targets_jnp[mask],  jacs_jnp[mask]
    X_val, Y_val, J_val = params_jnp[~mask], targets_jnp[~mask], jacs_jnp[~mask]
    print(f"Train: {X_tr.shape[0]}  Val: {X_val.shape[0]}")

    # Data-driven Jacobian scale for --jac-norm rms_*, computed from the
    # TRAINING Jacobians only (no validation leakage). 'rms_column' -> RMS over
    # (samples, k) per parameter, shape (n_params,); 'rms_kcolumn' -> RMS over
    # samples per (k, parameter), shape (N_k, n_params). eps guards analytic-
    # zero columns.
    jac_rms = None
    if args.jac_norm == 'rms_column':
        jac_rms = jnp.sqrt(jnp.mean(J_tr ** 2, axis=(0, 1))) + 1e-30
    elif args.jac_norm == 'rms_kcolumn':
        jac_rms = jnp.sqrt(jnp.mean(J_tr ** 2, axis=0)) + 1e-30
    elif args.jac_norm == 'power':
        col = jnp.sqrt(jnp.mean(J_tr ** 2, axis=(0, 1))) + 1e-30
        jac_rms = (col / jnp.exp(jnp.mean(jnp.log(col)))) ** args.jac_alpha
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
    loss_fn, losses_all_fn = make_sobolev_loss_fn(
        param_mean, param_std, feat_mean, feat_std,
        args.loss, args.scalar_output_bias, args.sobolev_lambda, args.jac_norm,
        jac_rms=jac_rms, deriv_agg=args.deriv_agg,
    )
    # jitted monitoring (the train-subset call used to run op by op, ~40 ms per epoch)
    val_losses_all = jit(losses_all_fn)

    # learning rate as a float64 array, the type the jitted step returns: no retrace per stage
    opt         = optax.inject_hyperparams(optax.adam)(jnp.asarray(args.learning_rates[0]))
    opt_state_w = opt.init(weights)
    opt_state_h = opt.init(h_params)

    if args.joint_optimizer:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, J_b):
            loss_val, (gw, gh) = value_and_grad(loss_fn, argnums=(0, 1))(
                weights, h_params, X_b, Y_b, J_b
            )
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val
    else:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, J_b):
            loss_val, gw = value_and_grad(loss_fn, argnums=0)(weights, h_params, X_b, Y_b, J_b)
            gh           = grad(loss_fn,            argnums=1)(weights, h_params, X_b, Y_b, J_b)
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
        print(f"\nStage {stage + 1}/{n_stages}  lr={lr}  batch_size={bs}  λ={args.sobolev_lambda}",
              flush=True)
        opt_state_w.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float64)
        opt_state_h.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float64)

        n_tr       = X_tr.shape[0]
        X_mon, Y_mon, J_mon = X_tr[:bs], Y_tr[:bs], J_tr[:bs]   # fixed train-loss monitor subset
        best_val   = np.inf
        stop_count = 0

        with trange(max_ep) as t:
            for epoch in t:
                key, sk = random.split(key)
                perm = random.permutation(sk, n_tr)
                X_sh = X_tr[perm]
                Y_sh = Y_tr[perm]
                J_sh = J_tr[perm]

                batch_losses = []
                for start in range(0, n_tr, bs):
                    X_b = X_sh[start : start + bs]
                    Y_b = Y_sh[start : start + bs]
                    J_b = J_sh[start : start + bs]
                    weights, h_params, opt_state_w, opt_state_h, batch_loss = update_step(
                        weights, h_params, opt_state_w, opt_state_h, X_b, Y_b, J_b
                    )
                    batch_losses.append(batch_loss)   # stays on device: no sync per step

                # Monitoring once per epoch, no grad; one device->host transfer
                val_all = val_losses_all(weights, h_params, X_val, Y_val, J_val)
                tr_all  = val_losses_all(weights, h_params, X_mon, Y_mon, J_mon)
                (val_total, val_fn, val_deriv), (tr_total, tr_fn, tr_deriv), tr_mean = (
                    jax.device_get((val_all, tr_all, jnp.mean(jnp.stack(batch_losses)))))
                val_total, val_fn, val_deriv = float(val_total), float(val_fn), float(val_deriv)

                # logsum batch losses are logs: report exp(mean), positive like the others
                history['train_loss'].append(float(np.exp(tr_mean)) if args.deriv_agg == "logsum"
                                            else float(tr_mean))
                history['train_loss_fn'].append(float(tr_fn))
                history['train_loss_deriv'].append(float(tr_deriv))
                history['val_loss'].append(val_total)
                history['val_loss_fn'].append(val_fn)
                history['val_loss_deriv'].append(val_deriv)
                history['lr'].append(lr)

                t.set_postfix(val=f"{val_total:.5f}", fn=f"{val_fn:.5f}", d=f"{val_deriv:.5f}")

                crit = val_fn if args.stop_on == "fn" else val_total
                if crit < best_val:
                    best_val   = crit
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
        print(f"  best val_{args.stop_on}={best_val:.6g}  final val_total={val_total:.6g}  "
              f"R²(final weights)={r2:.6f}")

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
        description="Sobolev training: P(k) emulator with derivative-matching loss.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # I/O
    p.add_argument("--data",   default="./emulator/training_data/training_data_10k.npz",
                   help="Input .npz; must contain dlogPk_dtheta")
    p.add_argument("--output", default="./emulator/runs/model_sobolev.pkl")
    # Sobolev
    p.add_argument("--sobolev-lambda", type=float, default=1.0, metavar="LAM",
                   help="Weight λ for the derivative loss term")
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
                   help="Legacy: gradients of weights and h_params from two backward passes. "
                        "Gives the same model as the default (Adam is elementwise), only slower")
    p.set_defaults(joint_optimizer=True)
    p.add_argument("--jac-norm",
                   choices=["none", "feat_std", "rms_column", "rms_kcolumn", "power"],
                   default="none",
                   help="Scale by which the derivative-loss residual is "
                        "weighted. 'none': raw ∂log10P/∂θ. 'feat_std': "
                        "J·param_std/feat_std (dimensionless, σ_P per σ_θ; "
                        "depends on the LHS box). 'rms_column': J/RMS_col(J_true) "
                        "(dimensionless, box-independent; one scale per "
                        "parameter). 'rms_kcolumn': per (k, parameter) — "
                        "over-weights Jacobian zero crossings.")
    p.add_argument("--jac-alpha", type=float, default=0.5,
                   help="--jac-norm power: exponent of the tempered column whitening "
                        "(0 = raw, 1 = equal relative weight per column)")
    p.add_argument("--deriv-agg", choices=["pooled", "logsum"], default="pooled",
                   help="pooled: RMSE_fn + λ·RMSE over all columns (original). logsum: "
                        "log RMSE_fn + λ·mean_i log RMSE_i (scale-free, per column)")
    p.add_argument("--stop-on", choices=["total", "fn"], default="total",
                   help="Early-stopping criterion: the training loss total (original) or "
                        "the value RMSE alone")
    p.add_argument("--scalar-output-bias", action="store_true")
    return p


def main():
    args = build_parser().parse_args()
    if not args.log_transform:
        raise SystemExit("--no-log-transform is not supported: the derivative loss compares the "
                         "network's d(output)/dθ with dlogPk_dtheta = ∂log10P/∂θ")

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
            "Re-generate with emulator/EH/generate_eh_data.py (EH) or with "
            "Jacobians enabled in generate_training_data.py (DISCO-EB)."
        )
    jacs_np = data["dlogPk_dtheta"]   # (N, N_k, n_params)

    if args.n_train > 0:
        params_np  = params_np[:args.n_train]
        spectra_np = spectra_np[:args.n_train]
        jacs_np    = jacs_np[:args.n_train]
        print(f"  subsetting to first {args.n_train} samples")

    param_names = ([str(x) for x in data["cosmo_params_names"]]
                   if "cosmo_params_names" in data else list(PARAM_NAMES))
    if len(param_names) != params_np.shape[1]:
        raise SystemExit(f"{len(param_names)} parameter names for {params_np.shape[1]} columns")

    print(f"  {params_np.shape[0]} cosmologies × {k_modes.shape[0]} k-modes × "
          f"{jacs_np.shape[2]} params")
    print(f"  loss={args.loss}  log_transform={args.log_transform}  "
          f"n_hidden={args.n_hidden}  stages={len(args.learning_rates)}  "
          f"λ={args.sobolev_lambda}  jac_norm={args.jac_norm}"
          + (f"(alpha={args.jac_alpha})" if args.jac_norm == "power" else "")
          + f"  deriv_agg={args.deriv_agg}  stop_on={args.stop_on}")

    t0 = time.time()
    weights, h_params, norm_stats, history = train(params_np, spectra_np, jacs_np, args)
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)

    save_model(weights, h_params, norm_stats, k_modes, param_names, args.output)

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_sobolev_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        train_time_seconds=train_time,
        title=f'train_sobolev.py — {os.path.basename(stem)}  λ={args.sobolev_lambda}',
    )


if __name__ == "__main__":
    main()
