#!/usr/bin/env python3
"""
emulator/train_factorized_sobolev.py — Sobolev (derivative-matching) training
for the factorized P(k) emulator.

Combines train_factorized.py's analytic reference (n_s/A_s exact by
construction, optionally a matched Eisenstein-Hu reference too) with
train_sobolev.py's derivative-loss machinery. Motivation and the critical
subtlety this script gets right are documented in
text_files/eh_reference_comparison.md; summary:

  * `--reference eh` (matched EH transfer + growth) makes P(k) values and the
    omega_b/omega_cdm/h Jacobians BETTER, but the z-Jacobian ~3-7x WORSE:
    jax_cosmo's growth analytically explains ~99% of z's true gradient (it is
    scale-independent, so it gives 0% k-shape benefit — only removes
    amplitude), leaving a residual z-signal at ~1% of its original scale.
    Trained with VALUES ONLY (train_factorized.py has no derivative loss),
    the network's ordinary value-fit gradient noise floor swamps that tiny
    signal.
  * Dropping growth (`--reference eh_no_growth`) does NOT cleanly fix this:
    growth's large variance reduction (feat_std shrinks ~2.3x) was also
    making the WHOLE regression better-conditioned; removing it nets WORSE
    fits almost everywhere (measured: P(k), omega_b, h all regressed below
    even the primordial-only reference).
  * The correct fix is to keep the well-conditioned `eh` reference AND
    explicitly supervise the RESIDUAL's Jacobian, forcing the network to
    resolve the tiny leftover z-signal precisely instead of leaving it to
    implicit value-fit smoothness.

THE KEY SUBTLETY: the Sobolev target is NOT the raw DISCO-EB Jacobian
dlogPk_dtheta. The analytic reference A(theta; k) depends on some of the
LEARNED parameters too (h in all three reference modes; additionally
omega_b/omega_cdm for 'eh'/'eh_no_growth', through the EH transfer function).
Since log10 P_true = G_NN(x4) + A(theta6; k), the correct residual-Jacobian
target for the network's marginal derivative is

    J_residual[..., i] = J_true[..., i] - d A/d theta_i     for i in LEARNED_IDX

computed via jacfwd(analytic_part) over the FULL 6-parameter input (chain
rule then automatically attributes each learned parameter's true gradient
correctly between the analytic and learned parts). Supervising raw J_true
instead would train the network against a double-counted target and bias the
reconstruction. n_s and ln10^10A_s are never network inputs, so they need no
Sobolev term at all — their Jacobian columns are exact by construction
regardless of how the network is trained (verified unchanged by this script).

Requires --data to contain 'dlogPk_dtheta' (e.g. training_data_10k.npz).
Produces a standard factorized_v1 pkl — loads and evaluates via
evaluate_factorized.py / train_factorized.load_model with NO changes needed;
inference (predict/predict_log10) is identical regardless of training method.

Example (the fix for the z-Jacobian regression):
    python3 emulator/train_factorized_sobolev.py \
        --reference eh --sobolev-lambda 1.0 \
        --test-data ./emulator/training_data/training_data_disco_eb_custom_k.npz \
        --output ./emulator/runs/model_factorized_sobolev_eh.pkl
"""

import argparse
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
from jax import jit, random, value_and_grad, grad, vmap
import numpy as np
import optax
from sklearn.metrics import r2_score
from tqdm import trange

sys.path.insert(0, os.path.dirname(__file__))
from utils import plot_sobolev_training_curves
from train import forward, init_params
from train_factorized import (
    PARAM_NAMES_FULL, LEARNED_IDX, PARAM_NAMES_LEARNED, KP, LN10,
    analytic_part, analytic_jacobian_columns, predict, predict_log10, resolve_reference,
    load_model,
)

jax.config.update("jax_enable_x64", True)


# ── Loss (value + Sobolev derivative term on the RESIDUAL) ────────────────────

def make_factorized_sobolev_loss_fn(param_mean, param_std, feat_mean, feat_std,
                                    loss_type, scalar_output_bias, lam,
                                    jac_norm="none", jac_rms=None, deriv_agg="pooled"):
    """Factory: returns (_loss, _losses_all), mirroring
    train_sobolev.make_sobolev_loss_fn's structure/options but operating on
    the 4-dim LEARNED input space and a residual Jacobian target (see module
    docstring for why raw J_true would be the wrong target).

    jac_norm: 'none' | 'feat_std' | 'rms_column' | 'rms_kcolumn' — identical
    semantics to train_sobolev.py, computed over the 4 learned columns.
    deriv_agg: 'pooled' (original) or 'logsum' — log RMSE_fn + lam * mean_i log RMSE_i over the
    4 learned columns, as in train_sobolev.py; _losses_all then reports exp(L), RMSE_fn and
    the geometric-mean column RMSE.
    """
    def _fwd(weights, h_params, x4):
        return forward(weights, h_params, param_mean, param_std,
                       feat_mean, feat_std, x4, scalar_output_bias)

    if jac_norm in ('rms_column', 'rms_kcolumn'):
        _jac_scale = 1.0 / jnp.asarray(jac_rms)
    elif jac_norm == 'feat_std':
        _jac_scale = param_std / feat_std[:, None]
    else:
        _jac_scale = 1.0

    def _logsum_parts(weights, h_params, X4, Y, J_res_true):
        preds  = vmap(lambda x: _fwd(weights, h_params, x))(X4)
        J_pred = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X4)
        rmse_fn = jnp.sqrt(jnp.mean((preds - Y) ** 2))
        rmse_i  = jnp.sqrt(jnp.mean(((J_pred - J_res_true) * _jac_scale) ** 2, axis=(0, 1)))
        return (jnp.log(rmse_fn) + lam * jnp.mean(jnp.log(rmse_i)), rmse_fn,
                jnp.exp(jnp.mean(jnp.log(rmse_i))))

    def _loss(weights, h_params, X4, Y, J_res_true):
        if deriv_agg == "logsum":
            return _logsum_parts(weights, h_params, X4, Y, J_res_true)[0]
        preds = vmap(lambda x: _fwd(weights, h_params, x))(X4)
        sq_fn = jnp.mean((preds - Y) ** 2)
        L_fn  = jnp.sqrt(sq_fn) if loss_type == "rmse" else sq_fn

        J_pred  = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X4)
        sq_d    = jnp.mean(((J_pred - J_res_true) * _jac_scale) ** 2)
        L_deriv = jnp.sqrt(sq_d) if loss_type == "rmse" else sq_d

        return L_fn + lam * L_deriv

    def _losses_all(weights, h_params, X4, Y, J_res_true):
        if deriv_agg == "logsum":
            log_total, rmse_fn, geo = _logsum_parts(weights, h_params, X4, Y, J_res_true)
            return jnp.exp(log_total), rmse_fn, geo
        preds = vmap(lambda x: _fwd(weights, h_params, x))(X4)
        sq_fn = jnp.mean((preds - Y) ** 2)
        L_fn  = jnp.sqrt(sq_fn) if loss_type == "rmse" else sq_fn

        J_pred  = vmap(jax.jacfwd(lambda x: _fwd(weights, h_params, x)))(X4)
        sq_d    = jnp.mean(((J_pred - J_res_true) * _jac_scale) ** 2)
        L_deriv = jnp.sqrt(sq_d) if loss_type == "rmse" else sq_d

        return L_fn + lam * L_deriv, L_fn, lam * L_deriv

    return _loss, _losses_all


# ── Training ──────────────────────────────────────────────────────────────────

def train(params_np, spectra_np, jacs_np, k_modes, args):
    """Multi-stage Sobolev training of the factorized residual.
    Returns (weights, h_params, norm_stats, history)."""
    key = random.PRNGKey(args.seed)

    params6 = jnp.asarray(params_np, dtype=jnp.float64)
    log10P  = jnp.asarray(np.log10(np.array(spectra_np, dtype=np.float64) + 1e-30))
    J_true6 = jnp.asarray(jacs_np, dtype=jnp.float64)          # (N, Nk, 6)

    # Analytic reference value + its FULL 6-column Jacobian (no network; cheap)
    A = analytic_part(params6, k_modes, args.reference)         # (N, Nk)
    targets = log10P - A

    def _A_single(theta6):
        return analytic_part(theta6, k_modes, args.reference)  # (6,) -> (Nk,)
    J_A6 = jax.vmap(jax.jacfwd(_A_single))(params6)             # (N, Nk, 6)

    learned_idx_arr = jnp.array(LEARNED_IDX)
    J_res_learned = J_true6[..., learned_idx_arr] - J_A6[..., learned_idx_arr]  # (N, Nk, 4)
    inputs = params6[:, learned_idx_arr]                        # (N, 4)

    # Diagnostics: variance reduction (as train_factorized.py) + how much of
    # each learned column's gradient the analytic reference already explains
    # (the "full capture" fractions from text_files/eh_reference_comparison.md)
    std_before = float(jnp.mean(jnp.std(log10P, axis=0)))
    std_after  = float(jnp.mean(jnp.std(targets, axis=0)))
    print(f"reference={args.reference}: mean per-k target std "
          f"{std_before:.4f} (raw log10 P) → {std_after:.4f} (residual)  "
          f"[{std_before / std_after:.2f}× reduction]")

    ref_rms  = jnp.sqrt(jnp.mean(J_true6[..., learned_idx_arr] ** 2, axis=(0, 1)))
    res_rms  = jnp.sqrt(jnp.mean(J_res_learned ** 2, axis=(0, 1)))
    capture  = 1.0 - res_rms / (ref_rms + 1e-30)
    print("Analytic Jacobian capture per learned column (RMS-based; the "
          "Sobolev term supervises only the remaining residual):")
    for i, pn in enumerate(PARAM_NAMES_LEARNED):
        print(f"    {pn:>10s}: capture {float(capture[i]):6.1%}   "
              f"RMS(J_true)={float(ref_rms[i]):.3e}   "
              f"RMS(residual)={float(res_rms[i]):.3e}")

    # Fixed train / val split — identical mask applied to inputs/targets/
    # residual-Jacobians/full-params6 (for the linear-P(k) diagnostic)
    n       = inputs.shape[0]
    n_val   = int(n * args.val_split)
    n_train = n - n_val
    key, sk = random.split(key)
    mask = random.permutation(
        sk, jnp.array([True] * n_train + [False] * n_val), independent=True
    )
    X_tr,  Y_tr,  J_tr  = inputs[mask],  targets[mask],  J_res_learned[mask]
    X_val, Y_val, J_val = inputs[~mask], targets[~mask], J_res_learned[~mask]
    P6_val = params6[~mask]
    print(f"Train: {X_tr.shape[0]}  Val: {X_val.shape[0]}  "
          f"(inputs: {PARAM_NAMES_LEARNED})")

    # Data-driven Jacobian scale for --jac-norm rms_*, from the TRAINING
    # residual only (no validation leakage) — mirrors train_sobolev.py.
    jac_rms = None
    if args.jac_norm == 'rms_column':
        jac_rms = jnp.sqrt(jnp.mean(J_tr ** 2, axis=(0, 1))) + 1e-30
    elif args.jac_norm == 'rms_kcolumn':
        jac_rms = jnp.sqrt(jnp.mean(J_tr ** 2, axis=0)) + 1e-30
    if jac_rms is not None:
        with np.printoptions(precision=3):
            print(f"jac-norm={args.jac_norm}: column RMS(residual J) = "
                  f"{np.array(jnp.sqrt(jnp.mean(J_tr ** 2, axis=(0, 1))))}")

    key, sk = random.split(key)
    weights, h_params = init_params(
        inputs.shape[1], args.n_hidden, targets.shape[1], sk,
        args.weight_init_scale, args.alpha_init_scale, args.beta_init,
    )

    param_mean = jnp.mean(inputs, axis=0)
    param_std  = jnp.std(inputs,  axis=0)
    feat_mean  = jnp.mean(targets, axis=0)
    feat_std   = jnp.std(targets,  axis=0)

    loss_fn, losses_all_fn = make_factorized_sobolev_loss_fn(
        param_mean, param_std, feat_mean, feat_std,
        args.loss, args.scalar_output_bias, args.sobolev_lambda, args.jac_norm,
        jac_rms=jac_rms, deriv_agg=args.deriv_agg,
    )
    val_losses_all = jit(losses_all_fn)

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

    norm_stats = {
        "param_mean": param_mean, "param_std": param_std,
        "feat_mean":  feat_mean,  "feat_std":  feat_std,
        "reference":  args.reference,
    }

    history = {
        'train_loss': [], 'train_loss_fn': [], 'train_loss_deriv': [],
        'val_loss': [], 'val_loss_fn': [], 'val_loss_deriv': [], 'lr': [],
    }

    n_stages = len(args.learning_rates)
    for stage, (lr, bs, max_ep, patience) in enumerate(
        zip(args.learning_rates, args.batch_sizes, args.max_epochs, args.patience)
    ):
        print(f"\nStage {stage + 1}/{n_stages}  lr={lr}  batch_size={bs}  "
              f"λ={args.sobolev_lambda}", flush=True)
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

                # jitted monitoring (the train-subset call used to run op by op)
                val_total, val_fn, val_deriv = val_losses_all(
                    weights, h_params, X_val, Y_val, J_val
                )
                tr_total, tr_fn, tr_deriv = val_losses_all(
                    weights, h_params, X_mon, Y_mon, J_mon
                )

                tr_mean = jnp.mean(jnp.stack(batch_losses))
                history['train_loss'].append(float(jnp.exp(tr_mean)) if args.deriv_agg == "logsum"
                                            else float(tr_mean))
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

        # End-of-stage diagnostics: reconstructed FULL (6-param) linear P(k),
        # exactly as train_factorized.py's diagnostic.
        val_preds_lin = predict(weights, h_params, norm_stats, k_modes,
                                np.array(P6_val),
                                scalar_output_bias=args.scalar_output_bias)
        Y_val_lin = 10.0 ** np.array(Y_val + analytic_part(P6_val, k_modes, args.reference))
        r2 = r2_score(Y_val_lin, val_preds_lin)
        frac = np.abs(val_preds_lin / Y_val_lin - 1.0)
        print(f"  val_total={best_val:.6f}  R²={r2:.6f}  "
              f"|dP/P| median={np.median(frac) * 100:.4f}%  "
              f"p95={np.percentile(frac, 95) * 100:.4f}%")

    norm_stats["scalar_output_bias"] = args.scalar_output_bias
    return weights, h_params, norm_stats, history


# ── Save ──────────────────────────────────────────────────────────────────────

def save_model(weights, h_params, norm_stats, k_modes, filename, *,
              sobolev_lambda, jac_norm):
    """Same 'factorized_v1' schema as train_factorized.py, plus 2 provenance
    fields — extra keys are ignored by train_factorized.load_model and
    evaluate_factorized.load_model, so the pkl is a drop-in factorized_v1
    model requiring no changes to evaluation tooling."""
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    payload = {
        "format": "factorized_v1",
        "weights": weights,
        "h_params": h_params,
        "param_mean": np.array(norm_stats["param_mean"]),
        "param_std":  np.array(norm_stats["param_std"]),
        "feat_mean":  np.array(norm_stats["feat_mean"]),
        "feat_std":   np.array(norm_stats["feat_std"]),
        "scalar_output_bias": norm_stats["scalar_output_bias"],
        "learned_idx": LEARNED_IDX,
        "param_names_full": PARAM_NAMES_FULL,
        "param_names_learned": PARAM_NAMES_LEARNED,
        "k_modes": np.asarray(k_modes),
        "k_p": KP,
        "reference": norm_stats.get("reference", "primordial"),
        "log_transform": True,
        "sobolev_lambda": sobolev_lambda,
        "jac_norm": jac_norm,
    }
    path = filename if filename.endswith(".pkl") else filename + ".pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Model saved → {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Sobolev training for the factorized matter P(k) emulator "
                    "(analytic n_s/A_s [+ optional EH shape/growth] reference, "
                    "derivative-matching loss on the residual).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data",
                   default="./emulator/training_data/training_data_10k.npz",
                   help="Input .npz; must contain dlogPk_dtheta")
    p.add_argument("--test-data", default=None,
                   help="Optional independent test .npz for final metrics")
    p.add_argument("--output",
                   default="./emulator/runs/model_factorized_sobolev.pkl")
    p.add_argument("--reference",
                   choices=["primordial", "primordial_mpc", "eh", "eh_no_growth"], default="eh",
                   help="Analytic part subtracted before learning (see "
                        "train_factorized.py). Default 'eh': with explicit "
                        "Sobolev supervision on the residual (this script), "
                        "'eh' is the recommended choice — it keeps the "
                        "well-conditioned growth-reduced target while the "
                        "derivative loss directly fixes the z-Jacobian "
                        "regression that 'eh' has under value-only training. "
                        "See text_files/eh_reference_comparison.md.")
    p.add_argument("--sobolev-lambda", type=float, default=1.0, metavar="LAM",
                   help="Weight λ for the derivative loss term")
    p.add_argument("--deriv-agg", choices=["pooled", "logsum"], default="pooled",
                   help="pooled: RMSE_fn + λ·RMSE over the learned columns (original). logsum: "
                        "log RMSE_fn + λ·mean_i log RMSE_i (scale-free, per column)")
    p.add_argument("--jac-norm",
                   choices=["none", "feat_std", "rms_column", "rms_kcolumn"],
                   default="none",
                   help="Scale for the residual-Jacobian loss term — same "
                        "semantics as train_sobolev.py, computed over the 4 "
                        "learned columns.")
    p.add_argument("--n-hidden", type=int, nargs="+", default=[512, 512, 512], metavar="N")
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
    p.add_argument("--loss", choices=["rmse", "mse"], default="rmse")
    p.add_argument("--weight-init-scale", type=float, default=1e-3, metavar="S")
    p.add_argument("--alpha-init-scale",  type=float, default=1e-3, metavar="S")
    p.add_argument("--beta-init", choices=["normal", "uniform"], default="normal")
    p.add_argument("--no-joint-optimizer", dest="joint_optimizer", action="store_false")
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
    args.reference = resolve_reference(args.reference, data)
    if "dlogPk_dtheta" not in data:
        raise SystemExit(
            "ERROR: 'dlogPk_dtheta' key not found in dataset.\n"
            "Generate Jacobians first (e.g. generate_jacobians_fast.py)."
        )
    jacs_np = data["dlogPk_dtheta"]

    if args.n_train > 0:
        params_np  = params_np[:args.n_train]
        spectra_np = spectra_np[:args.n_train]
        jacs_np    = jacs_np[:args.n_train]
        print(f"  subsetting to first {args.n_train} samples")

    print(f"  {params_np.shape[0]} cosmologies × {k_modes.shape[0]} k-modes")
    print(f"  reference={args.reference}: Sobolev training over "
          f"({', '.join(PARAM_NAMES_LEARNED)}); n_s/lnAs analytic (exact)  "
          f"λ={args.sobolev_lambda}  jac_norm={args.jac_norm}")

    t0 = time.time()
    weights, h_params, norm_stats, history = train(
        params_np, spectra_np, jacs_np, k_modes, args)
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)

    save_model(weights, h_params, norm_stats, k_modes, args.output,
              sobolev_lambda=args.sobolev_lambda, jac_norm=args.jac_norm)

    if args.test_data:
        td = np.load(args.test_data)
        if not np.allclose(td["k_modes"], k_modes):
            print("WARNING: test-set k grid differs from training grid — skipping")
        else:
            preds = predict(weights, h_params, norm_stats, k_modes,
                            td["cosmo_params_samples"],
                            scalar_output_bias=args.scalar_output_bias)
            frac = np.abs(preds / td["power_spectra"] - 1.0)
            print(f"\nTest set ({frac.shape[0]} cosmologies): "
                  f"|dP/P| median={np.median(frac) * 100:.4f}%  "
                  f"p95={np.percentile(frac, 95) * 100:.4f}%  "
                  f"max={np.max(frac) * 100:.2f}%")
            if "dlogPk_dtheta" in td:
                J_true_test = td["dlogPk_dtheta"]
                # full 6-column emulator Jacobian: network part + analytic part,
                # exactly as evaluate_factorized.compute_emulator_jacs does
                learned_idx_arr = jnp.array(LEARNED_IDX)

                def _log10p_single(x6):
                    x4 = x6[learned_idx_arr]
                    G = forward(weights, h_params,
                               norm_stats["param_mean"], norm_stats["param_std"],
                               norm_stats["feat_mean"],  norm_stats["feat_std"],
                               x4, args.scalar_output_bias)
                    return G + analytic_part(x6, k_modes, args.reference)

                jac_fn = jax.jit(vmap(jax.jacfwd(_log10p_single)))
                J_pred_test = np.array(jac_fn(jnp.asarray(td["cosmo_params_samples"])))
                ref_rms = np.sqrt(np.mean(J_true_test ** 2, axis=(0, 1))) + 1e-30
                rel_rms = np.sqrt(np.mean((J_pred_test - J_true_test) ** 2, axis=(0, 1))) / ref_rms
                print("Test-set Jacobian relative-RMS error per column:")
                for i, pn in enumerate(PARAM_NAMES_FULL):
                    print(f"    {pn:>14s}: {rel_rms[i]:.3e}")

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_sobolev_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        train_time_seconds=train_time,
        title=f'train_factorized_sobolev.py — {os.path.basename(stem)}  '
              f'reference={args.reference}  λ={args.sobolev_lambda}',
    )


if __name__ == "__main__":
    main()
