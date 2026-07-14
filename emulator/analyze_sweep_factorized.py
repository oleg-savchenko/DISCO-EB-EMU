#!/usr/bin/env python3
"""
analyze_sweep_factorized.py — Extend the n_train scaling analysis to the
factorized emulator (emulator/train_factorized.py).

Evaluates emulator/runs/sweep_n_train/factorized_n*.pkl on the same test set
and with the same metrics as analyze_sweep_n_train.py, merges the rows with
the existing standard/sobolev CSV, and plots all three modes together.

The direct question this answers: does the 4-D input space of the factorized
emulator buy accuracy at small N (sample-density argument), given that at
N=10k the P(k) accuracy was measured to be identical to the joint model?

Outputs (default --output-dir ./emulator/runs/scaling_analysis_factorized):
  scaling_sweep_with_factorized.csv   — merged per-(N, mode) metrics
  scaling_factorized_pk.png           — P(k) RMS error vs N, three modes
  scaling_factorized_jac.png          — Jacobian RMSE per param vs N, three modes
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax import vmap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import forward
from train_factorized import load_model as load_factorized, LEARNED_IDX, KP, LN10
from evaluate_sobolev import compute_metrics
from utils import compute_deriv_metrics, COSMO_PARAM_NAMES
from analyze_sweep_n_train import predicted_time, load_benchmark_row

COLORS = {'standard': '#2196F3', 'sobolev': '#FF5722', 'factorized': '#4CAF50'}


# ── Factorized model → full 6-param log10 P predictor ─────────────────────────

def make_log10_fn(weights, h_params, ns, k_modes):
    pm = jnp.asarray(ns['param_mean'])
    ps = jnp.asarray(ns['param_std'])
    fm = jnp.asarray(ns['feat_mean'])
    fs = jnp.asarray(ns['feat_std'])
    sob = bool(ns['scalar_output_bias'])
    k = jnp.asarray(k_modes)
    idx = jnp.array(LEARNED_IDX)

    def f(p6):
        G = forward(weights, h_params, pm, ps, fm, fs, p6[idx], sob)
        A = (p6[4] / LN10 - 10.0) + (p6[3] - 1.0) * jnp.log10(p6[2] * k / KP)
        return G + A
    return f


def evaluate_factorized(pkl_path, params, truth, true_jacs, param_names):
    weights, h_params, ns, k_modes = load_factorized(pkl_path)
    f = make_log10_fn(weights, h_params, ns, k_modes)

    preds = np.array(10.0 ** jax.jit(vmap(f))(jnp.asarray(params)))
    met = compute_metrics(truth, preds)

    jac_fn = jax.jit(vmap(jax.jacfwd(f)))
    pred_jacs = np.array(jac_fn(jnp.asarray(params)))     # (N, Nk, 6), dlog10P/dθ
    dm = compute_deriv_metrics(true_jacs, pred_jacs, param_names)
    return met, dm


# ── CLI / main ────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="n_train scaling analysis for the factorized emulator.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--sweep-dir', default='./emulator/runs/sweep_n_train')
    p.add_argument('--baseline-csv',
                   default='./emulator/runs/scaling_analysis/scaling_sweep_n_train.csv',
                   help='Existing standard/sobolev sweep CSV to merge with')
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_disco_eb_custom_k.npz')
    p.add_argument('--pk-csv',
                   default='./emulator/training_data/benchmark_results.csv')
    p.add_argument('--pk-bs', type=int, default=128)
    p.add_argument('--output-dir',
                   default='./emulator/runs/scaling_analysis_factorized')
    return p


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    td = np.load(args.data)
    params    = td['cosmo_params_samples']
    truth     = td['power_spectra']
    true_jacs = td['dlogPk_dtheta']
    param_names = (list(td['cosmo_params_names'])
                   if 'cosmo_params_names' in td else COSMO_PARAM_NAMES)
    print(f"Test set: {params.shape[0]} cosmologies × {truth.shape[1]} k-modes")

    def safe(p):
        return re.sub(r'[^a-zA-Z0-9]', '_', p)
    jac_col = [f'rmse_jac_{safe(p)}' for p in param_names]

    # P(k) generation-time model (factorized needs no Jacobian data)
    try:
        pk_compile, pk_batch = load_benchmark_row(args.pk_csv, args.pk_bs)
    except Exception:
        pk_compile, pk_batch = load_benchmark_row(args.pk_csv, 8)
        args.pk_bs = 8

    # Evaluate factorized models
    pkls = sorted(glob.glob(os.path.join(args.sweep_dir, 'factorized_n*.pkl')),
                  key=lambda f: int(re.search(r'_n(\d+)\.pkl$', f).group(1)))
    if not pkls:
        raise SystemExit(f"No factorized_n*.pkl in {args.sweep_dir}")

    rows = []
    for pkl_path in pkls:
        N = int(re.search(r'_n(\d+)\.pkl$', pkl_path).group(1))
        print(f"  factorized  N={N:6d} ...", end=' ', flush=True)
        met, dm = evaluate_factorized(pkl_path, params, truth, true_jacs,
                                      param_names)
        print(f"rms_frac_pk={met['rms_frac']:.3e}")
        row = {
            'n_train':     N,
            'mode':        'factorized',
            'gpu_time_s':  round(predicted_time(N, pk_compile, pk_batch,
                                                args.pk_bs), 2),
            'rms_frac_pk': met['rms_frac'],
        }
        for col, val in zip(jac_col, dm['rmse_per_param']):
            row[col] = float(val)
        rows.append(row)

    # Merge with baseline CSV
    if os.path.exists(args.baseline_csv):
        with open(args.baseline_csv) as f:
            for r in csv.DictReader(f):
                rows.append({k: (v if k == 'mode' else float(v))
                             for k, v in r.items()})
        print(f"Merged baseline rows from {args.baseline_csv}")
    else:
        print(f"WARNING: baseline CSV not found: {args.baseline_csv}")

    csv_out = os.path.join(args.output_dir, 'scaling_sweep_with_factorized.csv')
    fieldnames = ['n_train', 'mode', 'gpu_time_s', 'rms_frac_pk'] + jac_col
    with open(csv_out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['mode'], r['n_train'])))
    print(f"CSV → {csv_out}")

    # ── Plots ─────────────────────────────────────────────────────────────────

    def series(mode, key):
        sub = sorted([r for r in rows if r['mode'] == mode],
                     key=lambda r: r['n_train'])
        return (np.array([r['n_train'] for r in sub]),
                np.array([r[key] for r in sub]))

    modes = [m for m in ['standard', 'sobolev', 'factorized']
             if any(r['mode'] == m for r in rows)]

    # P(k) accuracy vs N
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in modes:
        n, v = series(m, 'rms_frac_pk')
        ax.loglog(n, v, 'o-', color=COLORS[m], label=m)
    ax.set_xlabel('N train')
    ax.set_ylabel('RMS fractional P(k) error')
    ax.set_title('P(k) accuracy vs training set size')
    ax.grid(True, which='both', ls='--', lw=0.4)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(args.output_dir, 'scaling_factorized_pk.png')
    fig.savefig(out, dpi=150)
    print(f"Plot → {out}")

    # Jacobian RMSE per parameter vs N
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, (pn, col) in enumerate(zip(param_names, jac_col)):
        ax = axes.flat[i]
        for m in modes:
            n, v = series(m, col)
            v = np.maximum(v, 1e-17)   # exact columns → log-plot floor
            ax.loglog(n, v, 'o-', color=COLORS[m], label=m)
        ax.set_title(f'∂log10P/∂{pn}')
        ax.grid(True, which='both', ls='--', lw=0.4)
        if i >= 3:
            ax.set_xlabel('N train')
        if i % 3 == 0:
            ax.set_ylabel('Jacobian RMSE')
    axes.flat[0].legend()
    fig.suptitle('Emulator Jacobian accuracy vs training set size')
    fig.tight_layout()
    out = os.path.join(args.output_dir, 'scaling_factorized_jac.png')
    fig.savefig(out, dpi=150)
    print(f"Plot → {out}")


if __name__ == '__main__':
    main()
