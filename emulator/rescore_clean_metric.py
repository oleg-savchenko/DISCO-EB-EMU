#!/usr/bin/env python3
"""
rescore_clean_metric.py — Rank trained (Sobolev) emulators on the CLEAN
error metric that the training objective is actually matched to, instead of
the zero-crossing-contaminated median_frac used by evaluate_sobolev.py.

Clean metric (relative RMS, robust to Jacobian zero crossings):
  E_fn         = RMS_{n,k}( log10 P_pred - log10 P_true )        [frac. P(k) err]
  E_deriv_i    = RMS_{n,k}( J_pred_i - J_true_i ) / RMS_{n,k}( J_true_i )
  E_deriv      = sqrt( mean_i E_deriv_i^2 )   (quadrature over columns —
                 exactly what --rms-jac column + --loss rmse minimises)

This is CPU-cheap (MLP inference + jacfwd through the small network), so it
runs on the login node in seconds.

Writes to a NEW directory (default clean_metric_rescore/ under the models'
common parent) with distinctive filenames — it never overwrites existing
eval outputs.

Usage:
    python3 emulator/rescore_clean_metric.py \
        --models runs/fast_jac_data_training/model_sobolev.pkl \
                 runs/fast_jac_data_training/model_sobolev_column.pkl \
                 runs/fast_jac_data_training/model_sobolev_kcolumn.pkl \
        --labels raw column kcolumn
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_sobolev import load_model, predict, compute_emulator_jacs
from utils import COSMO_PARAM_NAMES


def clean_metrics(model, params, Pk_true, J_true, param_names):
    """Return dict of E_fn and per-column + aggregate relative-RMS E_deriv."""
    Pk_pred = predict(model, params)                       # linear P(k)
    dlog_pred = np.log10(Pk_pred + 1e-30) - np.log10(Pk_true + 1e-30)
    E_fn = float(np.sqrt(np.mean(dlog_pred ** 2)))

    J_pred = compute_emulator_jacs(model, params)          # (N, Nk, n_params)
    # relative RMS per column: RMS(ΔJ_i) / RMS(J_true_i)
    dJ_rms   = np.sqrt(np.mean((J_pred - J_true) ** 2, axis=(0, 1)))   # (n_params,)
    ref_rms  = np.sqrt(np.mean(J_true ** 2,          axis=(0, 1))) + 1e-30
    E_col    = dJ_rms / ref_rms                             # (n_params,)
    E_deriv  = float(np.sqrt(np.mean(E_col ** 2)))          # quadrature aggregate
    return {'E_fn': E_fn, 'E_deriv': E_deriv,
            **{f'E_deriv_{p}': float(E_col[i]) for i, p in enumerate(param_names)}}


def build_parser():
    p = argparse.ArgumentParser(
        description="Re-score emulators on the clean relative-RMS metric.")
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--labels', nargs='+', default=None)
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_disco_eb_custom_k.npz')
    p.add_argument('--output-dir', default=None,
                   help='Default: clean_metric_rescore/ under the models\' '
                        'common parent directory')
    return p


def main():
    args = build_parser().parse_args()
    labels = args.labels or [os.path.splitext(os.path.basename(m))[0]
                             for m in args.models]
    if len(labels) != len(args.models):
        raise SystemExit("--labels count must match --models count")

    if args.output_dir is None:
        parent = os.path.dirname(os.path.abspath(args.models[0]))
        args.output_dir = os.path.join(parent, 'clean_metric_rescore')
    os.makedirs(args.output_dir, exist_ok=True)

    d = np.load(args.data)
    params  = d['cosmo_params_samples']
    Pk_true = d['power_spectra']
    J_true  = d['dlogPk_dtheta']
    param_names = (list(d['cosmo_params_names'])
                   if 'cosmo_params_names' in d.files else COSMO_PARAM_NAMES)
    print(f"Test set: {os.path.basename(args.data)}  "
          f"{params.shape[0]} cosmologies x {J_true.shape[1]} k-modes")
    print(f"Clean metric = relative RMS (robust to Jacobian zero crossings)\n")

    rows = []
    for label, path in zip(labels, args.models):
        m = load_model(path)
        r = clean_metrics(m, params, Pk_true, J_true, param_names)
        r['label'] = label
        rows.append(r)
        print(f"  {label:>10s}: E_fn={r['E_fn']:.3e}  E_deriv={r['E_deriv']:.3e}")

    # ── console table (per-column, with ratio to first model) ────────────────
    base = rows[0]
    print(f"\n{'metric':>16}" + "".join(f"{r['label']:>13}" for r in rows)
          + "".join(f"{r['label'][:8]+'/'+base['label'][:4]:>15}" for r in rows[1:]))
    keys = ['E_fn'] + [f'E_deriv_{p}' for p in param_names] + ['E_deriv']
    disp = ['P(k)'] + [f'dJ/{p}' for p in param_names] + ['J aggregate']
    for k, name in zip(keys, disp):
        line = f"{name:>16}" + "".join(f"{r[k]:>13.3e}" for r in rows)
        line += "".join(f"{r[k]/base[k]:>15.2f}" for r in rows[1:])
        print(line)

    # ── CSV ──────────────────────────────────────────────────────────────────
    csv_path = os.path.join(args.output_dir, 'clean_metric_summary.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['label', 'E_fn', 'E_deriv']
                           + [f'E_deriv_{p}' for p in param_names])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"\nCSV  -> {csv_path}")

    # ── grouped bar chart: per-column relative-RMS, models side by side ──────
    COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']
    cats = param_names + ['aggregate']
    x = np.arange(len(cats))
    width = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, r in enumerate(rows):
        vals = [r[f'E_deriv_{p}'] for p in param_names] + [r['E_deriv']]
        ax.bar(x + (j - (len(rows) - 1) / 2) * width, vals, width,
               label=r['label'], color=COLORS[j % len(COLORS)])
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([f'${c}$' if c != 'aggregate' else c for c in cats],
                       rotation=30, ha='right')
    ax.set_ylabel('relative RMS Jacobian error')
    ax.set_title('Clean metric: relative-RMS Jacobian error per column '
                 '(lower = better)')
    ax.legend()
    ax.grid(True, axis='y', which='both', ls='--', lw=0.4, alpha=0.5)
    fig.tight_layout()
    png = os.path.join(args.output_dir, 'clean_metric_jac_bars.png')
    fig.savefig(png, dpi=150)
    print(f"Plot -> {png}")

    # ── P(k) vs Jacobian scatter (the frontier view) ────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    for j, r in enumerate(rows):
        ax.scatter(r['E_fn'], r['E_deriv'], s=90, color=COLORS[j % len(COLORS)],
                   label=r['label'], zorder=3)
        ax.annotate(r['label'], (r['E_fn'], r['E_deriv']),
                    textcoords='offset points', xytext=(6, 4), fontsize=9)
    ax.set_xlabel('E_fn  (RMS fractional P(k) error)')
    ax.set_ylabel('E_deriv  (aggregate relative-RMS Jacobian error)')
    ax.set_title('P(k) vs Jacobian error (lower-left = better)')
    ax.grid(True, ls='--', lw=0.4, alpha=0.5)
    fig.tight_layout()
    png2 = os.path.join(args.output_dir, 'clean_metric_frontier.png')
    fig.savefig(png2, dpi=150)
    print(f"Plot -> {png2}")


if __name__ == '__main__':
    main()
