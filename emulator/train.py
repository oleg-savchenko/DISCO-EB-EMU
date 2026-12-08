#!/usr/bin/env python3
"""
emulator/train.py — Clean training script for DISCO-EB matter power spectrum emulator.

Default hyperparameters reproduce emulator/jax_nn.py results in a clean form.

Key bugs fixed relative to emulator/train_cpj.py (which underperforms):
  1. No loss-space mismatch: --log-transform is applied consistently to both
     targets and forward pass; loss is always computed in the same space.
  2. Near-zero beta init N(0, scale) instead of Uniform[0,1].
  3. Multi-stage learning rate annealing (5 stages by default).

Note on --no-joint-optimizer: both paths take the gradients of weights and activation
parameters at the same point and update them with Adam, which is elementwise, so they give
bit-identical models. The legacy path only costs a second backward pass.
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
from utils import plot_training_curves, COSMO_PARAM_NAMES

jax.config.update("jax_enable_x64", True)

PARAM_NAMES = COSMO_PARAM_NAMES   # fallback when the npz has no cosmo_params_names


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
    Returns denormalised output in training-target space
    (log10 space if --log-transform was used, linear P(k) otherwise).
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


# ── Loss ─────────────────────────────────────────────────────────────────────

def make_loss_fn(param_mean, param_std, feat_mean, feat_std, loss_type, scalar_output_bias=False):
    """
    Factory: returns loss(weights, h_params, X, Y) → scalar.
    Normalization stats and loss type are captured as compile-time constants
    so that JIT does not retrace when data changes.
    """
    def _loss(weights, h_params, X, Y):
        preds = vmap(
            lambda x: forward(weights, h_params, param_mean, param_std, feat_mean, feat_std, x,
                              scalar_output_bias)
        )(X)
        sq = jnp.mean((preds - Y) ** 2)
        return jnp.sqrt(sq) if loss_type == "rmse" else sq
    return _loss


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
    for i in range(len(arch) - 2):   # one alpha/beta pair per hidden layer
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

def train(params_np, spectra_np, args):
    """Multi-stage training. Returns (weights, h_params, norm_stats)."""
    key = random.PRNGKey(args.seed)

    # Preprocessing
    params_jnp = jnp.asarray(params_np, dtype=jnp.float64)
    if args.log_transform:
        targets_raw = np.log10(np.array(spectra_np, dtype=np.float64) + 1e-30)
    else:
        targets_raw = np.array(spectra_np, dtype=np.float64)
    targets_jnp = jnp.asarray(targets_raw)

    param_mean = jnp.mean(params_jnp, axis=0)
    param_std  = jnp.std(params_jnp,  axis=0)
    feat_mean  = jnp.mean(targets_jnp, axis=0)
    feat_std   = jnp.std(targets_jnp,  axis=0)

    # Fixed train / val split
    n       = params_jnp.shape[0]
    n_val   = int(n * args.val_split)
    n_train = n - n_val
    key, sk = random.split(key)
    mask = random.permutation(
        sk, jnp.array([True] * n_train + [False] * n_val), independent=True
    )
    X_tr, Y_tr   = params_jnp[mask],  targets_jnp[mask]
    X_val, Y_val = params_jnp[~mask], targets_jnp[~mask]
    print(f"Train: {X_tr.shape[0]}  Val: {X_val.shape[0]}")

    # Initialise network
    key, sk = random.split(key)
    weights, h_params = init_params(
        params_jnp.shape[1], args.n_hidden, targets_jnp.shape[1], sk,
        args.weight_init_scale, args.alpha_init_scale, args.beta_init,
    )

    # Loss function (normalization stats baked in as constants)
    loss_fn     = make_loss_fn(param_mean, param_std, feat_mean, feat_std, args.loss,
                               args.scalar_output_bias)
    val_loss_fn = jit(loss_fn)

    # One optax transform, two Adam states (equivalent to one: Adam is elementwise); the
    # learning rate is set per stage as a float64 array, the type the jitted step returns,
    # so a stage change does not retrace update_step
    opt         = optax.inject_hyperparams(optax.adam)(jnp.asarray(args.learning_rates[0]))
    opt_state_w = opt.init(weights)
    opt_state_h = opt.init(h_params)

    # JIT update step — defined once, compiled on first call
    if args.joint_optimizer:
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b):
            loss_val, (gw, gh) = value_and_grad(loss_fn, argnums=(0, 1))(
                weights, h_params, X_b, Y_b
            )
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val
    else:
        # Two backward passes at the same point (legacy, as jax_nn.py): same result, slower
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b):
            loss_val, gw = value_and_grad(loss_fn, argnums=0)(weights, h_params, X_b, Y_b)
            gh           = grad(loss_fn,            argnums=1)(weights, h_params, X_b, Y_b)
            upd_w, opt_state_w = opt.update(gw, opt_state_w)
            upd_h, opt_state_h = opt.update(gh, opt_state_h)
            weights  = optax.apply_updates(weights,  upd_w)
            h_params = optax.apply_updates(h_params, upd_h)
            return weights, h_params, opt_state_w, opt_state_h, loss_val

    # Stage loop
    history  = {'train_loss': [], 'val_loss': [], 'lr': []}
    n_stages = len(args.learning_rates)
    for stage, (lr, bs, max_ep, patience) in enumerate(
        zip(args.learning_rates, args.batch_sizes, args.max_epochs, args.patience)
    ):
        print(f"\nStage {stage + 1}/{n_stages}  lr={lr}  batch_size={bs}", flush=True)
        opt_state_w.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float64)
        opt_state_h.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float64)

        n_tr       = X_tr.shape[0]
        best_val   = np.inf
        stop_count = 0

        with trange(max_ep) as t:
            for epoch in t:
                key, sk = random.split(key)
                perm   = random.permutation(sk, n_tr)
                X_sh   = X_tr[perm]
                Y_sh   = Y_tr[perm]

                batch_losses = []
                for start in range(0, n_tr, bs):
                    X_b = X_sh[start : start + bs]
                    Y_b = Y_sh[start : start + bs]
                    weights, h_params, opt_state_w, opt_state_h, batch_loss = update_step(
                        weights, h_params, opt_state_w, opt_state_h, X_b, Y_b
                    )
                    batch_losses.append(batch_loss)   # stays on device: no sync per step

                val_loss = float(val_loss_fn(weights, h_params, X_val, Y_val))
                history['train_loss'].append(float(jnp.mean(jnp.stack(batch_losses))))
                history['val_loss'].append(val_loss)
                history['lr'].append(lr)
                t.set_postfix(val_loss=f"{val_loss:.6f}")

                if val_loss < best_val:
                    best_val   = val_loss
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
        print(f"  best val_loss={best_val:.6f}  final val_loss={val_loss:.6f}  "
              f"R²(final weights)={r2:.6f}")

    norm_stats = {
        "param_mean": np.array(param_mean),
        "param_std":     np.array(param_std),
        "feat_mean":     np.array(feat_mean),
        "feat_std":      np.array(feat_std),
        "log_transform":       args.log_transform,
        "scalar_output_bias":  args.scalar_output_bias,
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


def load_model(filename):
    """Return (weights, h_params, norm_stats, k_modes, param_names)."""
    path = filename if filename.endswith(".pkl") else filename + ".pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)
    if len(data) == 11:
        weights, h_params, param_mean, param_std, feat_mean, feat_std, \
            _, param_names, _, k_modes, log_transform = data
        scalar_output_bias = False
    else:
        weights, h_params, param_mean, param_std, feat_mean, feat_std, \
            _, param_names, _, k_modes, log_transform, scalar_output_bias = data
    norm_stats = {
        "param_mean":         param_mean, "param_std": param_std,
        "feat_mean":          feat_mean,  "feat_std":  feat_std,
        "log_transform":      log_transform,
        "scalar_output_bias": scalar_output_bias,
    }
    return weights, h_params, norm_stats, k_modes, param_names


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Train a matter P(k) emulator on DISCO-EB training data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # I/O
    p.add_argument("--data",
                   default="./emulator/training_data/training_data_10k.npz")
    p.add_argument("--output", default="./emulator/runs/model.pkl")
    # Architecture
    p.add_argument("--n-hidden", type=int, nargs="+", default=[512, 512, 512], metavar="N")
    # Per-stage schedule (all lists must have the same length)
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
    # Experimental flags (defaults reproduce jax_nn.py)
    p.add_argument("--loss", choices=["rmse", "mse"], default="rmse",
                   help="Loss: rmse (as jax_nn.py) or mse (as train_cpj.py)")
    p.add_argument("--no-log-transform", dest="log_transform", action="store_false",
                   help="Disable log10(Pk) transform (default: enabled)")
    p.set_defaults(log_transform=True)
    p.add_argument("--weight-init-scale", type=float, default=1e-3, metavar="S",
                   help="Std of N(0,S) weight init (jax_nn.py: 1e-3; train_cpj.py: 0.1)")
    p.add_argument("--alpha-init-scale",  type=float, default=1e-3, metavar="S",
                   help="Std of N(0,S) alpha (activation gate) init")
    p.add_argument("--beta-init", choices=["normal", "uniform"], default="normal",
                   help="Beta init: normal≈0 (jax_nn.py) or uniform U[0,1] (train_cpj.py)")
    p.add_argument("--no-joint-optimizer", dest="joint_optimizer", action="store_false",
                   help="Legacy: gradients of weights and h_params from two backward passes. "
                        "Gives the same model as the default (Adam is elementwise), only slower")
    p.set_defaults(joint_optimizer=True)
    p.add_argument("--scalar-output-bias", action="store_true",
                   help="Use b[-1] scalar bias on output layer (reproduces jax_nn.py behaviour)")
    return p


def main():
    args = build_parser().parse_args()

    # Validate equal-length stage lists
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
    param_names = ([str(x) for x in data["cosmo_params_names"]]
                   if "cosmo_params_names" in data else list(PARAM_NAMES))
    if len(param_names) != params_np.shape[1]:
        raise SystemExit(f"{len(param_names)} parameter names for {params_np.shape[1]} columns")
    if args.n_train > 0:
        params_np  = params_np[:args.n_train]
        spectra_np = spectra_np[:args.n_train]
        print(f"  subsetting to first {args.n_train} samples")
    print(f"  {params_np.shape[0]} cosmologies × {k_modes.shape[0]} k-modes")
    print(f"  loss={args.loss}  log_transform={args.log_transform}"
          f"  n_hidden={args.n_hidden}  stages={len(args.learning_rates)}")

    t0 = time.time()
    weights, h_params, norm_stats, history = train(params_np, spectra_np, args)
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)

    save_model(weights, h_params, norm_stats, k_modes, param_names, args.output)

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        config=vars(args),
        train_time_seconds=train_time,
        title=f'train.py — {os.path.basename(stem)}',
    )


if __name__ == "__main__":
    main()
