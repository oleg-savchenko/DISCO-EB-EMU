#!/usr/bin/env python3
"""
emulator/evaluate_factorized.py — Evaluate factorized_v1 models alongside
standard train.py / jax_nn.py models.

Extends evaluate_sobolev.py to handle the factorized_v1 pkl format produced
by train_factorized.py. The factorized model splits

    log10 P(k; θ) = A(n_s, lnAs, h; k) + G(ω_b, ω_cdm, h, z; k)

so its network takes 4 inputs instead of 6, and the n_s / lnAs Jacobian
columns are analytically exact. This script computes the full 6-column
Jacobian correctly by differentiating through both the network and the
analytic part.

Usage:
    python3 emulator/evaluate_factorized.py \\
        --models emulator/runs/model_factorized.pkl \\
                 emulator/runs/model_discoeb_joint.pkl \\
        --labels factorized joint \\
        --output-dir emulator/runs/eval_factorized_vs_joint
"""

import argparse
import os
import pickle
import sys

import jax
import jax.numpy as jnp
from jax import vmap
from jax.nn import sigmoid
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(__file__))
from utils import compute_deriv_metrics, plot_deriv_comparison, \
                  plot_pk_rms, plot_jac_rms, plot_jac_summary
import train_factorized as fac


# ── Activation ────────────────────────────────────────────────────────────────

def _activation(x, alpha, beta):
    return jnp.multiply(
        jnp.add(beta, jnp.multiply(sigmoid(jnp.multiply(alpha, x)), jnp.subtract(1., beta))),
        x,
    )


# ── Forward passes (non-factorized formats) ───────────────────────────────────

def _forward_train_py(weights, h_params, param_mean, param_std, feat_mean, feat_std, x):
    """train.py format: full bias vector on output layer."""
    h = (x - param_mean) / param_std
    for (W, b), (a, beta) in zip(weights[:-1], h_params):
        h = _activation(jnp.dot(h, W.T) + b, a, beta)
    W_out, b_out = weights[-1]
    return (jnp.dot(h, W_out.T) + b_out) * feat_std + feat_mean


def _forward_jax_nn(weights, h_params, param_mean, param_std, feat_mean, feat_std, x):
    """jax_nn.py format: b[-1] scalar bias on output layer."""
    h = (x - param_mean) / param_std
    for (W, b), (a, beta) in zip(weights[:-1], h_params):
        h = _activation(jnp.dot(h, W.T) + b, a, beta)
    W_out, b_out = weights[-1]
    return (jnp.dot(h, W_out.T) + b_out[-1]) * feat_std + feat_mean


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(path):
    """Load factorized_v1 dict, or train.py (11/12-element) / jax_nn.py (13-element) pkl."""
    path = path if path.endswith('.pkl') else path + '.pkl'
    with open(path, 'rb') as f:
        data = pickle.load(f)

    # ── factorized_v1 ──
    if isinstance(data, dict) and data.get('format') == 'factorized_v1':
        norm_stats = {k: data[k] for k in
                      ('param_mean', 'param_std', 'feat_mean', 'feat_std',
                       'scalar_output_bias')}
        norm_stats['reference'] = data.get('reference', 'primordial')
        return {
            'format':       'factorized_v1',
            'weights':      data['weights'],
            'h_params':     data['h_params'],
            'norm_stats':   norm_stats,
            'k_modes':      np.asarray(data['k_modes']),
            'log_transform': True,
            # Expose 4-dim norm stats so plotting code that reads param_mean etc. works
            'param_mean':   jnp.asarray(data['param_mean']),
            'param_std':    jnp.asarray(data['param_std']),
            'feat_mean':    jnp.asarray(data['feat_mean']),
            'feat_std':     jnp.asarray(data['feat_std']),
        }

    # ── tuple formats ──
    if len(data) == 12:
        weights, h_params, param_mean, param_std, feat_mean, feat_std, \
            _, param_names, _, k_modes, log_transform, scalar_output_bias = data
        fmt = 'train.py'
    elif len(data) == 11:
        weights, h_params, param_mean, param_std, feat_mean, feat_std, \
            _, param_names, _, k_modes, log_transform = data
        scalar_output_bias = False
        fmt = 'train.py'
    elif len(data) == 13:
        weights, h_params, param_mean, param_std, feat_mean, feat_std, \
            _, _, _, k_modes, _, _, _ = data
        log_transform      = True
        scalar_output_bias = True
        fmt = 'jax_nn.py'
    else:
        raise ValueError(f"Unrecognised pkl format ({len(data)} elements): {path}")

    _fwd = _forward_jax_nn if scalar_output_bias else _forward_train_py

    return {
        'format':        fmt,
        'weights':       weights,
        'h_params':      h_params,
        'param_mean':    jnp.asarray(param_mean),
        'param_std':     jnp.asarray(param_std),
        'feat_mean':     jnp.asarray(feat_mean),
        'feat_std':      jnp.asarray(feat_std),
        'k_modes':       np.asarray(k_modes),
        'log_transform': log_transform,
        '_forward':      _fwd,
    }


# ── Inference ──────────────────────────────────────────────────────────────────

def predict(model, params_np):
    """Batch inference → linear P(k), shape (N, n_k). Accepts full 6-param input."""
    if model['format'] == 'factorized_v1':
        return fac.predict(
            model['weights'], model['h_params'], model['norm_stats'],
            model['k_modes'], params_np,
            scalar_output_bias=model['norm_stats']['scalar_output_bias'],
        )
    fwd = model['_forward']
    pm, ps = model['param_mean'], model['param_std']
    fm, fs = model['feat_mean'],  model['feat_std']
    w, h   = model['weights'],    model['h_params']
    out = vmap(lambda x: fwd(w, h, pm, ps, fm, fs, x))(jnp.asarray(params_np))
    if model['log_transform']:
        out = 10.0 ** out
    return np.array(out)


def compute_emulator_jacs(model, params_np):
    """Compute ∂log10P/∂θ via jacfwd. Shape (N, N_k, n_params).

    For factorized_v1: differentiates through both the 4-input network and the
    analytic A(n_s, lnAs, h; k) part, so all 6 Jacobian columns are correct.
    The n_s and lnAs columns are analytically exact by construction.
    """
    if model['format'] == 'factorized_v1':
        w,  hp = model['weights'],   model['h_params']
        ns      = model['norm_stats']
        km      = model['k_modes']

        _learned_idx = jnp.array(fac.LEARNED_IDX)

        reference = ns.get('reference', 'primordial')

        def _log10p_single(x6):
            # x6 shape (6,) — differentiate through network + analytic part
            x4 = x6[_learned_idx]
            G  = fac.forward(
                w, hp,
                ns['param_mean'], ns['param_std'],
                ns['feat_mean'],  ns['feat_std'],
                x4, ns['scalar_output_bias'],
            )
            return G + fac.analytic_part(x6, km, reference)

        jac_fn = jax.jit(vmap(jax.jacfwd(_log10p_single)))
        return np.array(jac_fn(jnp.asarray(params_np)))

    fwd = model['_forward']
    w, h = model['weights'], model['h_params']
    pm, ps = model['param_mean'], model['param_std']
    fm, fs = model['feat_mean'],  model['feat_std']
    jac_fn = jax.jacfwd(lambda x: fwd(w, h, pm, ps, fm, fs, x))
    return np.array(jax.jit(vmap(jac_fn))(jnp.asarray(params_np)))


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(truth, preds):
    frac = (preds - truth) / (np.abs(truth) + 1e-30)
    abs_frac = np.abs(frac)
    return {
        'r2_overall':      r2_score(truth.ravel(), preds.ravel()),
        'r2_per_k':        np.array([r2_score(truth[:, i], preds[:, i])
                                     for i in range(truth.shape[1])]),
        'frac_median':     np.median(frac, axis=0),
        'frac_p16':        np.percentile(frac, 16, axis=0),
        'frac_p84':        np.percentile(frac, 84, axis=0),
        'frac_p2':         np.percentile(frac,  2, axis=0),
        'frac_p98':        np.percentile(frac, 98, axis=0),
        'rms_frac':        float(np.sqrt(np.mean(frac ** 2))),
        'median_abs_frac': float(np.median(abs_frac)),
        'p95_abs_frac':    float(np.percentile(abs_frac, 95)),
        'max_abs_frac':    float(np.max(abs_frac)),
        'rmse':            float(np.sqrt(np.mean((preds - truth) ** 2))),
    }


# ── Plots (P(k) accuracy) ──────────────────────────────────────────────────────

COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']


def plot_examples(k, truth, preds_list, labels, n_show=8, output=None):
    ncols    = 4
    nrows    = n_show // ncols
    n_panels = 3 if len(preds_list) >= 2 else 2
    hr_unit  = [3, 1, 1] if n_panels == 3 else [3, 1]

    fig, axes = plt.subplots(
        nrows * n_panels, ncols,
        figsize=(ncols * 3.5, nrows * (2 + n_panels)),
        gridspec_kw={'height_ratios': hr_unit * nrows},
        sharex=True)
    fig.subplots_adjust(hspace=0.05)

    idx = np.random.choice(len(truth), size=n_show, replace=False)

    for j, i in enumerate(idx):
        row_base = (j // ncols) * n_panels
        col      = j % ncols
        ax_pk    = axes[row_base,     col]
        ax_res   = axes[row_base + 1, col]
        ax_rat   = axes[row_base + 2, col] if n_panels == 3 else None

        ax_pk.loglog(k, truth[i], 'k-', lw=1.5, label='truth')
        frac_list = []
        for preds, label, color in zip(preds_list, labels, COLORS):
            ax_pk.loglog(k, preds[i], '--', lw=1.2, color=color, label=label)
            frac = (preds[i] - truth[i]) / truth[i]
            frac_list.append(frac)
            ax_res.semilogx(k, frac * 100, '-', lw=1, color=color)

        ax_res.axhline(0, color='k', lw=0.8, ls='--')
        ax_res.set_ylabel('% err', fontsize=7)
        ax_pk.set_ylabel('P(k)', fontsize=7)
        ax_pk.tick_params(labelsize=6)
        ax_res.tick_params(labelsize=6)

        if j == 0:
            ax_pk.legend(fontsize=6, loc='lower left')

        if ax_rat is not None:
            ratio = np.abs(frac_list[0]) / (np.abs(frac_list[1]) + 1e-10)
            mean_ratio = np.mean(ratio)
            ratio = np.clip(ratio, 1e-2, 1e3)
            ax_rat.semilogy(k, ratio, '-', lw=1, color='tab:blue',
                            label=f'mean: {mean_ratio:.1f}×')
            ax_rat.axhline(1, color='gray', lw=0.8, ls='--')
            ax_rat.legend(fontsize=6)
            ax_rat.set_ylabel('|e₀/e₁|', fontsize=7)
            ax_rat.tick_params(labelsize=6)

    for col in range(ncols):
        axes[-1, col].set_xlabel('k [h/Mpc]', fontsize=8)

    fig.suptitle('Example P(k): truth vs emulators', fontsize=11, y=1.01)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=150, bbox_inches='tight')
        print(f"Saved → {output}")
    plt.close()


def plot_statistics(k, metrics_list, labels, output=None):
    fig, (ax_frac, ax_r2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for met, label, color in zip(metrics_list, labels, COLORS):
        ax_frac.fill_between(k, met['frac_p2']  * 100, met['frac_p98'] * 100,
                             alpha=0.15, color=color)
        ax_frac.fill_between(k, met['frac_p16'] * 100, met['frac_p84'] * 100,
                             alpha=0.30, color=color)
        ax_frac.semilogx(k, met['frac_median'] * 100, '-', lw=1.5, color=color, label=label)
        ax_r2.semilogx(k, 1 - met['r2_per_k'], '-', lw=1.5, color=color, label=label)
    ax_frac.axhline(0, color='k', lw=0.8, ls='--')
    ax_frac.set_ylabel('Fractional error [%]')
    ax_frac.set_title('Fractional residuals (median, 1σ, 2σ bands)')
    ax_frac.legend(fontsize=9)
    ax_frac.grid(True, which='both', ls='--', lw=0.4)
    ax_r2.axhline(0, color='k', lw=0.8, ls='--')
    ax_r2.set_ylabel('1 − R²(k)')
    ax_r2.set_xlabel('k [h/Mpc]')
    ax_r2.set_title('Emulation defect per k-mode  (lower = better)')
    ax_r2.legend(fontsize=9)
    ax_r2.grid(True, which='both', ls='--', lw=0.4)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=150, bbox_inches='tight')
        print(f"Saved → {output}")
    plt.close()


def plot_r2_comparison(metrics_list, labels, output=None):
    metric_keys  = ['r2_overall', 'rms_frac', 'median_abs_frac', 'p95_abs_frac', 'max_abs_frac', 'rmse']
    metric_names = ['R² overall', 'RMS frac err', 'Median |frac err|', '95th pct |frac err|',
                    'Max |frac err|', 'RMSE']
    n_met = len(metric_keys)
    n_mod = len(labels)
    x     = np.arange(n_met)
    width = 0.8 / n_mod
    fig, ax = plt.subplots(figsize=(10, 5))
    for m, (met, label, color) in enumerate(zip(metrics_list, labels, COLORS)):
        vals = [met[k] for k in metric_keys]
        bars = ax.bar(x + m * width - 0.4 + width / 2, vals, width,
                      label=label, color=color, alpha=0.8)
        for bar, v in zip(bars, vals):
            fmt = f'{v:.2e}' if v < 0.001 or v > 999 else f'{v:.4f}'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    fmt, ha='center', va='bottom', fontsize=6.5, rotation=90)

    if n_mod == 2:
        all_finite = [metrics_list[m][k] for k in metric_keys for m in range(2)
                      if np.isfinite(metrics_list[m][k]) and metrics_list[m][k] > 0]
        y_max = max(all_finite) if all_finite else 1.0
        ax.set_ylim(0, y_max * 1.65)
        for i, mk in enumerate(metric_keys):
            v0 = metrics_list[0][mk]
            v1 = metrics_list[1][mk]
            if abs(v1) < 1e-30:
                continue
            ratio  = v0 / v1
            x0     = x[i] + 0 * width - 0.4 + width / 2
            x1     = x[i] + 1 * width - 0.4 + width / 2
            x_mid  = (x0 + x1) / 2
            offset = max(max(v0, v1) * 0.12, y_max * 0.025)
            y_line = max(v0, v1) + offset
            ax.plot([x0, x0], [v0, y_line], color='k', lw=0.8)
            ax.plot([x1, x1], [v1, y_line], color='k', lw=0.8)
            ax.plot([x0, x1], [y_line, y_line], color='k', lw=0.8)
            ax.text(x_mid, y_line + y_max * 0.01, f'{ratio:.2g}×',
                    ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=15, ha='right')
    ax.set_title('P(k) summary metrics comparison')
    ax.legend()
    ax.grid(axis='y', ls='--', lw=0.5)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=150, bbox_inches='tight')
        print(f"Saved → {output}")
    plt.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Evaluate factorized_v1 and/or standard P(k) emulators.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_disco_eb_custom_k.npz',
                   help='Input .npz (cosmo_params_samples, k_modes, power_spectra[, dlogPk_dtheta])')
    p.add_argument('--models', nargs='+', required=True, metavar='PKL')
    p.add_argument('--labels', nargs='+', metavar='LABEL')
    p.add_argument('--n-eval', type=int, default=0, metavar='N',
                   help='Number of random samples to evaluate (0 = all)')
    p.add_argument('--n-examples', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output-dir', default='./emulator/runs/eval_factorized')
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = build_parser().parse_args()

    if args.labels is None:
        args.labels = [os.path.splitext(os.path.basename(m))[0] for m in args.models]
    if len(args.labels) != len(args.models):
        raise SystemExit("--labels must have the same length as --models")

    print(f"Loading {args.data} ...", flush=True)
    d           = np.load(args.data)
    params_all  = d['cosmo_params_samples']
    spectra_all = d['power_spectra']
    k_modes     = d['k_modes']
    print(f"  {params_all.shape[0]} cosmologies × {k_modes.shape[0]} k-modes")

    has_jacs    = 'dlogPk_dtheta' in d
    param_names = list(d['cosmo_params_names']) if 'cosmo_params_names' in d else \
                  ['omega_b', 'omega_cdm', 'h', 'n_s', 'ln10As', 'z']
    if not has_jacs:
        print("WARNING: 'dlogPk_dtheta' not found — skipping derivative plots.")

    rng     = np.random.default_rng(args.seed)
    n_total = params_all.shape[0]
    n_eval  = n_total if args.n_eval == 0 else min(args.n_eval, n_total)
    idx     = rng.choice(n_total, size=n_eval, replace=False)
    params  = params_all[idx]
    truth   = spectra_all[idx]
    true_jacs = d['dlogPk_dtheta'][idx] if has_jacs else None
    print(f"  Evaluating on {n_eval} samples (seed={args.seed})\n")

    preds_list         = []
    metrics_list       = []
    deriv_metrics_list = []
    pred_jacs_list     = []

    for path, label in zip(args.models, args.labels):
        print(f"Loading model: {label} ({path})", flush=True)
        model = load_model(path)
        print(f"  Format: {model['format']}  log_transform={model['log_transform']}")

        preds = predict(model, params)
        met   = compute_metrics(truth, preds)
        preds_list.append(preds)
        metrics_list.append(met)

        print(f"  P(k): R²={met['r2_overall']:.6f}  "
              f"rms_frac={met['rms_frac']:.5f}  "
              f"median|frac|={met['median_abs_frac']:.5f}  "
              f"p95={met['p95_abs_frac']:.5f}  max={met['max_abs_frac']:.5f}")

        if has_jacs:
            print(f"  Computing emulator Jacobians via jacfwd ...", flush=True)
            pred_jacs = compute_emulator_jacs(model, params)
            pred_jacs_list.append(pred_jacs)
            dm = compute_deriv_metrics(true_jacs, pred_jacs, param_names)
            deriv_metrics_list.append(dm)
            print(f"  Jacobian R² per param: " +
                  "  ".join(f"{n}={v:.4f}" for n, v in zip(param_names, dm['r2_per_param'])))
            print(f"  Jacobian median|rel| per param: " +
                  "  ".join(f"{n}={v:.4f}" for n, v in zip(param_names, dm['frac_median_per_param'])))

    # Summary table — P(k)
    print("\n" + "=" * 70)
    print("P(k) ACCURACY")
    print(f"{'Metric':<22}" + "".join(f"{l:>16}" for l in args.labels))
    print("-" * 70)
    rows = [
        ("R² overall",          'r2_overall',      '.6f'),
        ("RMS frac err",         'rms_frac',         '.5f'),
        ("Median |frac err|",   'median_abs_frac',  '.5f'),
        ("95th pct |frac err|", 'p95_abs_frac',     '.5f'),
        ("Max |frac err|",      'max_abs_frac',     '.5f'),
        ("RMSE",                'rmse',             '.4e'),
    ]
    for name, key, fmt in rows:
        vals = "".join(f"{m[key]:>16{fmt}}" for m in metrics_list)
        print(f"{name:<22}{vals}")
    print("=" * 70)

    if has_jacs and deriv_metrics_list:
        print("\nJACOBIAN ACCURACY  (median |rel err| per parameter)")
        print(f"{'Param':<14}" + "".join(f"{l:>16}" for l in args.labels))
        print("-" * (14 + 16 * len(args.labels)))
        for i, pname in enumerate(param_names):
            vals = "".join(f"{dm['frac_median_per_param'][i]:>16.5f}"
                           for dm in deriv_metrics_list)
            print(f"{pname:<14}{vals}")
        print()
        print(f"{'Param':<14}" + "".join(f"{l:>16}" for l in args.labels))
        print(f"{'(R²)':<14}" + "".join(f"{'—':>16}" for _ in args.labels))
        for i, pname in enumerate(param_names):
            vals = "".join(f"{dm['r2_per_param'][i]:>16.6f}"
                           for dm in deriv_metrics_list)
            print(f"{pname:<14}{vals}")
        print("=" * 70)

    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.join(args.output_dir, 'eval')

    scalar_keys = ['r2_overall', 'rms_frac', 'median_abs_frac', 'p95_abs_frac', 'max_abs_frac', 'rmse']
    with open(stem + '_summary.csv', 'w') as f:
        f.write('model,' + ','.join(scalar_keys) + '\n')
        for label, met in zip(args.labels, metrics_list):
            f.write(f"{label}," + ','.join(f"{met[k]:.8g}" for k in scalar_keys) + '\n')
    print(f"Saved → {stem}_summary.csv")

    per_k_fields = ['r2_per_k', 'frac_median', 'frac_p2', 'frac_p16', 'frac_p84', 'frac_p98']
    header = 'k_h_Mpc'
    for label in args.labels:
        for field in per_k_fields:
            header += f',{label}_{field}'
    with open(stem + '_per_k.csv', 'w') as f:
        f.write(header + '\n')
        for i, k in enumerate(k_modes):
            row = f"{k:.8g}"
            for met in metrics_list:
                for field in per_k_fields:
                    row += f",{met[field][i]:.8g}"
            f.write(row + '\n')
    print(f"Saved → {stem}_per_k.csv")

    if has_jacs and deriv_metrics_list:
        deriv_header = 'model'
        for pname in param_names:
            deriv_header += f',r2_{pname},median_frac_{pname},p95_frac_{pname},max_frac_{pname}'
        with open(stem + '_deriv_summary.csv', 'w') as f:
            f.write(deriv_header + '\n')
            for label, dm in zip(args.labels, deriv_metrics_list):
                row = label
                for i in range(len(param_names)):
                    row += (f",{dm['r2_per_param'][i]:.8g}"
                            f",{dm['frac_median_per_param'][i]:.8g}"
                            f",{dm['frac_p95_per_param'][i]:.8g}"
                            f",{dm['frac_max_per_param'][i]:.8g}")
                f.write(row + '\n')
        print(f"Saved → {stem}_deriv_summary.csv")

    plot_examples(k_modes, truth, preds_list, args.labels,
                  n_show=args.n_examples, output=stem + '_examples.png')
    plot_statistics(k_modes, metrics_list, args.labels,
                    output=stem + '_statistics.png')
    plot_r2_comparison(metrics_list, args.labels,
                       output=stem + '_summary.png')
    log_truth = np.log10(truth + 1e-30)
    log_preds = [np.log10(p + 1e-30) for p in preds_list]
    plot_pk_rms(k_modes, log_truth, log_preds, args.labels,
                output=stem + '_rms_pk.png')

    if has_jacs and pred_jacs_list:
        plot_deriv_comparison(
            k_modes, true_jacs, pred_jacs_list, args.labels, param_names,
            output=stem + '_deriv_comparison.png',
        )
        plot_jac_rms(
            k_modes, true_jacs, pred_jacs_list, args.labels, param_names,
            output=stem + '_rms_jac.png',
        )
        plot_jac_summary(
            deriv_metrics_list, args.labels, param_names,
            output=stem + '_summary_jac.png',
        )


if __name__ == '__main__':
    main()
