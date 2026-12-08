#!/usr/bin/env python3
"""
emulator/train_factorized.py — Train a matter P(k) emulator with the exact
(n_s, ln10^10 A_s) dependence factored out analytically.

The DISCO-EB pipeline computes (get_power + the h^3 unit factor in utils.py):

    P(k_h; theta) = 2 pi^2 A_s (k/k_p)^(n_s-1) k^-3 deltam(k)^2 h^3,   k = h * k_h

and deltam never depends on (n_s, A_s) — they appear nowhere in
model_synchronous, the initial conditions, or the background (verified by
grep over src/discoeb). Hence exactly:

    log10 P = A(n_s, lnAs, h; k_h) + G(k_h; omega_b, omega_cdm, h, z)

    A = (lnAs/ln10 - 10) + (n_s - 1) * log10(h * k_h / k_p)
    G = everything else — a function of only 4 parameters.

This script trains the network on the residual G with 4 inputs
[omega_b, omega_cdm, h, z] instead of 6. Consequences:

  * The same N-sample LHS covers a 4-D space instead of 6-D (projecting the
    6-D samples loses nothing, since G provably does not depend on the
    discarded coordinates).
  * Emulator derivatives w.r.t. n_s and lnAs are analytically exact by
    construction — no Sobolev supervision needed for those two columns.
  * The lnAs amplitude (±1 dex across the prior) and the n_s tilt are removed
    from the targets, shrinking feat_std.

Training is always in log10 space (the factorization is additive only there).

The model pickle is a DICT tagged {"format": "factorized_v1"} — intentionally
incompatible with evaluate.py's tuple formats so it fails loudly instead of
being silently mis-evaluated. Use predict() from this module (it accepts the
full 6-parameter input and returns linear P(k), so downstream comparisons stay
drop-in).

Example:
    python3 emulator/train_factorized.py \
        --data ./emulator/training_data/training_data_10k.npz \
        --test-data ./emulator/training_data/training_data_disco_eb_custom_k.npz \
        --output ./emulator/runs/model_factorized.pkl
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
from utils import plot_training_curves
from train import forward, init_params, make_loss_fn

jax.config.update("jax_enable_x64", True)

PARAM_NAMES_FULL = ["omega_b", "omega_cdm", "h", "n_s", "ln10^{10}A_s", "z"]
LEARNED_IDX = [0, 1, 2, 5]            # omega_b, omega_cdm, h, z
PARAM_NAMES_LEARNED = [PARAM_NAMES_FULL[i] for i in LEARNED_IDX]
KP = 0.05                             # pivot scale [1/Mpc], as in utils.py
LN10 = float(np.log(10.0))


# ── Analytic reference (subtracted from targets, re-added at inference) ────────

def _eh_reference(params6, k_modes, include_growth=True):
    """Matched Eisenstein-Hu reference log10 P_ref (transfer + analytic
    primordial + h^3 units [+ growth]), from compare_eh_discoeb.eh_log10_pk_raw,
    vmapped over the batch. Lazy import so the default 'primordial' path needs
    no jax_cosmo. k_modes in h/Mpc. Returns (..., Nk).

    The EH reference contains the SAME analytic primordial as DISCO-EB
    (lnAs, n_s), so it cancels in the residual log10 P_true - P_ref: the learned
    part is still a function of (omega_b, omega_cdm, h, z) only, and the exact
    n_s/lnAs Jacobian columns are preserved (see analytic_jacobian_columns).

    include_growth: see eh_log10_pk_raw docstring — set False (reference=
    'eh_no_growth') to avoid starving the z-residual (growth is scale-
    independent, gives 0% shape/k-structure benefit, but analytically explains
    ~99% of z's FULL Jacobian, pushing what's left below the network's
    value-loss gradient-fitting noise floor and making the z-Jacobian WORSE
    than the primordial-only reference — measured ~3-7x, see
    text_files/eh_reference_comparison.md).
    """
    import sys as _sys
    _td = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training_data')
    if _td not in _sys.path:
        _sys.path.insert(0, _td)
    from compare_eh_discoeb import eh_log10_pk_raw
    k = jnp.asarray(k_modes)
    params6 = jnp.asarray(params6)
    # eh_log10_pk_raw expects a single (6,) cosmology; support arbitrary
    # leading (batch) dims like the primordial branch does, by flattening,
    # vmapping once, and reshaping back.
    lead_shape = params6.shape[:-1]
    flat = params6.reshape((-1, params6.shape[-1]))
    out = jax.vmap(lambda c: eh_log10_pk_raw(c, k, include_growth))(flat)
    return out.reshape(lead_shape + (k.shape[0],))


def analytic_part(params6, k_modes, reference="primordial"):
    """Analytic log10 reference subtracted from the training targets.

    reference='primordial' (default): A(theta; k) = the primordial factor only
        (lnAs/ln10 - 10) + (n_s - 1) log10(h k / k_p)  — exact, k in h/Mpc.
    reference='primordial_mpc': the same for k in 1/Mpc and P in Mpc^3
        (datagen_v2/upstream data): (lnAs/ln10 - 10) + (n_s - 1) log10(k / k_p).
        Selected automatically from the npz's k_units (resolve_reference).
    reference='eh': the matched Eisenstein-Hu reference (primordial + EH
        transfer + growth + units). The network then learns the smaller,
        BAO-localised correction R = log10 P_true - P_ref_EH. NOTE: measured to
        make the z-Jacobian ~3-7x WORSE than 'primordial' (growth analytically
        over-explains z, starving the learned residual's z-signal below the
        network's fitting-noise floor) even though P(k) values and the other
        Jacobian columns (omega_b/omega_cdm/h) improve. Prefer 'eh_no_growth'
        unless you have Sobolev/derivative supervision on the residual.
    reference='eh_no_growth': matched EH transfer only (no growth term) — same
        omega_b/omega_cdm/h shape benefit as 'eh', but z's response is left
        fully to the network (as in 'primordial'), avoiding the z-Jacobian
        degradation. Recommended default for EH-referenced training.

    params6: (..., 6) full parameter vectors; k_modes: (Nk,) in h/Mpc.
    Returns (..., Nk). In ALL modes the result carries the identical primordial
    dependence, so n_s/lnAs cancel in the residual and stay exact.
    """
    if reference == "eh":
        return _eh_reference(params6, k_modes, include_growth=True)
    if reference == "eh_no_growth":
        return _eh_reference(params6, k_modes, include_growth=False)
    params6 = jnp.asarray(params6)
    k = jnp.asarray(k_modes)
    h    = params6[..., 2:3]
    ns   = params6[..., 3:4]
    lnAs = params6[..., 4:5]
    if reference == "primordial_mpc":
        # k already in 1/Mpc and P in Mpc^3 (datagen_v2/upstream data): no h anywhere
        return (lnAs / LN10 - 10.0) + (ns - 1.0) * jnp.log10(k / KP)
    return (lnAs / LN10 - 10.0) + (ns - 1.0) * jnp.log10(h * k / KP)


def resolve_reference(reference, data):
    """Pick the reference matching the dataset's k units ('k_units' key, h/Mpc if absent).

    'primordial' on a 1/Mpc dataset becomes 'primordial_mpc'; the EH references assume
    h/Mpc and are refused on 1/Mpc data."""
    k_units = str(data["k_units"]) if "k_units" in data else "h/Mpc"
    if k_units == "1/Mpc":
        if reference == "primordial":
            print("k_units = 1/Mpc: using reference 'primordial_mpc' "
                  "(A = lnAs/ln10 - 10 + (n_s - 1) log10(k/k_p))")
            return "primordial_mpc"
        if reference != "primordial_mpc":
            raise SystemExit(f"reference '{reference}' assumes k in h/Mpc; this dataset is in 1/Mpc")
    elif reference == "primordial_mpc":
        raise SystemExit("reference 'primordial_mpc' needs a dataset with k_units = 1/Mpc")
    return reference


def analytic_jacobian_columns(params6, k_modes, reference="primordial"):
    """Exact d log10 P / d(n_s, lnAs) — for free, no network involved.

    Returns dict of two (..., Nk) arrays. Useful for assembling full 6-column
    emulator Jacobians next to jacfwd of the learned part.
    """
    params6 = jnp.asarray(params6)
    k = jnp.asarray(k_modes)
    h = params6[..., 2:3]
    return {
        "n_s":          jnp.broadcast_to(jnp.log10((k if reference == "primordial_mpc" else h * k) / KP),
                                         params6.shape[:-1] + (k.shape[0],)),
        "ln10^{10}A_s": jnp.full(params6.shape[:-1] + (k.shape[0],), 1.0 / LN10),
    }


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(weights, h_params, norm_stats, k_modes, params6_np, *,
            scalar_output_bias=False):
    """Batch inference from FULL 6-parameter input. Returns linear P(k)."""
    params6 = jnp.asarray(params6_np)
    x4 = params6[:, LEARNED_IDX]
    G = vmap(
        lambda x: forward(weights, h_params,
                          norm_stats["param_mean"], norm_stats["param_std"],
                          norm_stats["feat_mean"],  norm_stats["feat_std"],
                          x, scalar_output_bias)
    )(x4)
    log10P = G + analytic_part(params6, k_modes,
                               norm_stats.get("reference", "primordial"))
    return np.array(10.0 ** log10P)


def predict_log10(weights, h_params, norm_stats, k_modes, params6_np, *,
                  scalar_output_bias=False):
    """Same as predict() but returns log10 P — differentiable end to end."""
    params6 = jnp.asarray(params6_np)
    x4 = params6[:, LEARNED_IDX]
    G = vmap(
        lambda x: forward(weights, h_params,
                          norm_stats["param_mean"], norm_stats["param_std"],
                          norm_stats["feat_mean"],  norm_stats["feat_std"],
                          x, scalar_output_bias)
    )(x4)
    return G + analytic_part(params6, k_modes,
                             norm_stats.get("reference", "primordial"))


# ── Training ──────────────────────────────────────────────────────────────────

def train(params_np, spectra_np, k_modes, args):
    """Multi-stage training on the factorized residual.
    Returns (weights, h_params, norm_stats, history)."""
    key = random.PRNGKey(args.seed)

    params6 = jnp.asarray(params_np, dtype=jnp.float64)
    log10P = jnp.asarray(np.log10(np.array(spectra_np, dtype=np.float64) + 1e-30))

    # Subtract the analytic reference; learn only the residual
    A = analytic_part(params6, k_modes, args.reference)
    targets = log10P - A
    inputs = params6[:, LEARNED_IDX]

    # Diagnostic: how much target variance the factorization removed
    std_before = float(jnp.mean(jnp.std(log10P, axis=0)))
    std_after  = float(jnp.mean(jnp.std(targets, axis=0)))
    print(f"reference={args.reference}: mean per-k target std "
          f"{std_before:.4f} (raw log10 P) → {std_after:.4f} (residual)  "
          f"[{std_before / std_after:.2f}× reduction]")

    param_mean = jnp.mean(inputs, axis=0)
    param_std  = jnp.std(inputs,  axis=0)
    feat_mean  = jnp.mean(targets, axis=0)
    feat_std   = jnp.std(targets,  axis=0)

    # Fixed train / val split (same construction as train.py)
    n       = inputs.shape[0]
    n_val   = int(n * args.val_split)
    n_train = n - n_val
    key, sk = random.split(key)
    mask = random.permutation(
        sk, jnp.array([True] * n_train + [False] * n_val), independent=True
    )
    X_tr, Y_tr   = inputs[mask],  targets[mask]
    X_val, Y_val = inputs[~mask], targets[~mask]
    P6_val       = params6[~mask]
    print(f"Train: {X_tr.shape[0]}  Val: {X_val.shape[0]}  "
          f"(inputs: {PARAM_NAMES_LEARNED})")

    key, sk = random.split(key)
    weights, h_params = init_params(
        inputs.shape[1], args.n_hidden, targets.shape[1], sk,
        args.weight_init_scale, args.alpha_init_scale, args.beta_init,
    )

    loss_fn     = make_loss_fn(param_mean, param_std, feat_mean, feat_std,
                               args.loss, args.scalar_output_bias)
    val_loss_fn = jit(loss_fn)

    opt         = optax.inject_hyperparams(optax.adam)(jnp.asarray(args.learning_rates[0]))
    opt_state_w = opt.init(weights)
    opt_state_h = opt.init(h_params)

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
        @jit
        def update_step(weights, h_params, opt_state_w, opt_state_h, X_b, Y_b):
            loss_val, gw = value_and_grad(loss_fn, argnums=0)(weights, h_params, X_b, Y_b)
            gh           = grad(loss_fn,            argnums=1)(weights, h_params, X_b, Y_b)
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
                perm = random.permutation(sk, n_tr)
                X_sh = X_tr[perm]
                Y_sh = Y_tr[perm]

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

        # End-of-stage diagnostics on reconstructed linear P(k)
        val_preds_lin = predict(weights, h_params, norm_stats, k_modes,
                                np.array(P6_val),
                                scalar_output_bias=args.scalar_output_bias)
        Y_val_lin = 10.0 ** np.array(Y_val + analytic_part(P6_val, k_modes, args.reference))
        r2 = r2_score(Y_val_lin, val_preds_lin)
        frac = np.abs(val_preds_lin / Y_val_lin - 1.0)
        print(f"  val_loss={best_val:.6f}  R²={r2:.6f}  "
              f"|dP/P| median={np.median(frac) * 100:.4f}%  "
              f"p95={np.percentile(frac, 95) * 100:.4f}%")

    norm_stats["scalar_output_bias"] = args.scalar_output_bias
    return weights, h_params, norm_stats, history


# ── Save / load ───────────────────────────────────────────────────────────────

def save_model(weights, h_params, norm_stats, k_modes, filename):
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
        "log_transform": True,   # always; the factorization is additive in log space
    }
    path = filename if filename.endswith(".pkl") else filename + ".pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Model saved → {path}")


def load_model(filename):
    """Return (weights, h_params, norm_stats, k_modes). Raises on wrong format."""
    path = filename if filename.endswith(".pkl") else filename + ".pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not (isinstance(data, dict) and data.get("format") == "factorized_v1"):
        raise ValueError(f"{path} is not a factorized_v1 model — "
                         "use train.py's load_model for tuple-format pickles")
    norm_stats = {k: data[k] for k in
                  ("param_mean", "param_std", "feat_mean", "feat_std",
                   "scalar_output_bias")}
    norm_stats["reference"] = data.get("reference", "primordial")
    return data["weights"], data["h_params"], norm_stats, data["k_modes"]


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Train a factorized matter P(k) emulator "
                    "(analytic n_s/A_s part + learned 4-parameter residual).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data",
                   default="./emulator/training_data/training_data_10k.npz")
    p.add_argument("--test-data", default=None,
                   help="Optional independent test .npz for final metrics")
    p.add_argument("--output", default="./emulator/runs/model_factorized.pkl")
    p.add_argument("--reference",
                   choices=["primordial", "primordial_mpc", "eh", "eh_no_growth"], default="primordial",
                   help="Analytic part subtracted before learning. 'primordial': "
                        "n_s/A_s factor only (default). 'eh': matched "
                        "Eisenstein-Hu reference (primordial + transfer + growth) "
                        "— improves P(k) and omega_b/omega_cdm/h Jacobians but "
                        "makes the z-Jacobian ~3-7x WORSE (growth over-explains "
                        "z's gradient, starving the learned residual below the "
                        "network's fitting-noise floor). 'eh_no_growth': same "
                        "transfer benefit, z left to the network as in "
                        "'primordial' — avoids the z-Jacobian regression; "
                        "RECOMMENDED over 'eh'. n_s/A_s Jacobians stay exact in "
                        "all three. See text_files/eh_reference_comparison.md.")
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
    if args.n_train > 0:
        params_np  = params_np[:args.n_train]
        spectra_np = spectra_np[:args.n_train]
        print(f"  subsetting to first {args.n_train} samples")
    print(f"  {params_np.shape[0]} cosmologies × {k_modes.shape[0]} k-modes")
    print(f"  reference={args.reference}: learning residual over "
          f"({', '.join(PARAM_NAMES_LEARNED)}); n_s/lnAs analytic (exact)")

    t0 = time.time()
    weights, h_params, norm_stats, history = train(params_np, spectra_np, k_modes, args)
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)

    save_model(weights, h_params, norm_stats, k_modes, args.output)

    # Independent test-set metrics (same quantities evaluate.py reports)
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

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        config=vars(args),
        train_time_seconds=train_time,
        title=f'train_factorized.py — {os.path.basename(stem)}',
    )


if __name__ == "__main__":
    main()
