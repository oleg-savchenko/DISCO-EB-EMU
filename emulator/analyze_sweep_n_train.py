#!/usr/bin/env python3
"""
analyze_sweep_n_train.py — Emulator accuracy vs training set size.

Evaluates all standard/sobolev models in a sweep directory on the full test
set, computes GPU data-generation time from benchmark CSVs, and produces
three scaling plots comparing accuracy per GPU-hour.

Outputs (in --output-dir):
  scaling_sweep_n_train.csv          — per-(N, mode) metrics
  scaling_sweep_n_train_pk.png       — P(k) RMS error vs N and vs GPU time
  scaling_sweep_n_train_jac.png      — Jacobian RMSE per param vs N and time
  scaling_sweep_n_train_ratio.png    — standard/sobolev improvement ratio vs N
"""

import argparse
import csv
import glob
import math
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_sobolev import load_model, predict, compute_emulator_jacs, compute_metrics
from utils import compute_deriv_metrics, COSMO_PARAM_NAMES


# ── GPU time model (from analyze_benchmark.py) ────────────────────────────────

def predicted_time(N, compile_s, mean_batch_s, batch_size):
    n_batches = math.ceil(N / batch_size)
    return compile_s + max(0, n_batches - 1) * mean_batch_s


def load_benchmark_row(csv_path, batch_size):
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if int(row['batch_size']) == batch_size:
                return float(row['compile_s']), float(row['mean_batch_s'])
    raise ValueError(f"batch_size={batch_size} not found in {csv_path}")


# ── Discovery ─────────────────────────────────────────────────────────────────

def discover_n_values(sweep_dir):
    return sorted({
        int(re.search(r'_n(\d+)\.pkl$', f).group(1))
        for f in glob.glob(os.path.join(sweep_dir, 'standard_n*.pkl'))
    })


# ── Plotting helpers ──────────────────────────────────────────────────────────

COLORS  = {'standard': '#2196F3', 'sobolev': '#FF5722'}
MARKERS = {'standard': 'o',       'sobolev': 's'}


def power_fit(x, y):
    """Fit log(y) = α·log(x) + C; return (α, y_fit array)."""
    mask = (x > 0) & (y > 0) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan, np.full_like(x, np.nan, dtype=float)
    slope, intercept = np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)
    return slope, np.exp(intercept) * x ** slope


def plot_pair(ax, x_std, y_std, x_sob, y_sob, xlabel, ylabel, title=None):
    """Plot standard + sobolev on one axes with power-law fit lines."""
    for x, y, mode in [(x_std, y_std, 'standard'), (x_sob, y_sob, 'sobolev')]:
        slope, y_fit = power_fit(x, y)
        c, m = COLORS[mode], MARKERS[mode]
        label = f'{mode}  (α={slope:.2f})' if np.isfinite(slope) else mode
        ax.loglog(x, y, marker=m, color=c, lw=1.5, label=label)
        ax.loglog(x, y_fit, '--', color=c, lw=0.8, alpha=0.6)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if title:
        ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Analyze emulator accuracy vs training set size.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--sweep-dir',
                   default='./emulator/runs/sweep_n_train',
                   help='Directory containing standard_n*.pkl and sobolev_n*.pkl')
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_disco_eb_custom_k.npz',
                   help='Test dataset (.npz with dlogPk_dtheta)')
    p.add_argument('--pk-csv',
                   default='./emulator/training_data/benchmark_results.csv')
    p.add_argument('--jac-csv',
                   default='./emulator/training_data/benchmark_jacobians.csv')
    p.add_argument('--pk-bs',  type=int, default=128,
                   help='Batch size used for P(k) generation')
    p.add_argument('--jac-bs', type=int, default=8,
                   help='Batch size used for Jacobian generation')
    p.add_argument('--output-dir', default=None,
                   help='Output directory (default: <sweep-dir>/scaling_analysis)')
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = build_parser().parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(args.sweep_dir, 'scaling_analysis')
    os.makedirs(args.output_dir, exist_ok=True)

    # Benchmark timing
    pk_compile,  pk_batch  = load_benchmark_row(args.pk_csv,  args.pk_bs)
    jac_compile, jac_batch = load_benchmark_row(args.jac_csv, args.jac_bs)
    print(f"P(k) timing  (bs={args.pk_bs}):  compile={pk_compile:.1f}s  "
          f"per_batch={pk_batch:.2f}s")
    print(f"Jac  timing  (bs={args.jac_bs}): compile={jac_compile:.1f}s  "
          f"per_batch={jac_batch:.2f}s")

    # Test data
    print(f"\nLoading test data: {args.data}")
    td = np.load(args.data)
    params     = td['cosmo_params_samples']
    truth      = td['power_spectra']
    true_jacs  = td['dlogPk_dtheta']
    param_names = (list(td['cosmo_params_names'])
                   if 'cosmo_params_names' in td else COSMO_PARAM_NAMES)
    n_params = len(param_names)
    print(f"  {params.shape[0]} cosmologies  ·  {true_jacs.shape[1]} k-modes  "
          f"·  {n_params} params")

    # Sanitised column names for CSV
    def safe(p):
        return re.sub(r'[^a-zA-Z0-9]', '_', p)
    jac_col = [f'rmse_jac_{safe(p)}' for p in param_names]

    # Discover N values
    n_values = discover_n_values(args.sweep_dir)
    if not n_values:
        raise SystemExit(f"No standard_n*.pkl found in {args.sweep_dir}")
    print(f"\nFound N values: {n_values}\n")

    # Main evaluation loop
    rows = []
    for N in n_values:
        t_pk  = predicted_time(N, pk_compile,  pk_batch,  args.pk_bs)
        t_jac = predicted_time(N, jac_compile, jac_batch, args.jac_bs)

        for mode in ['standard', 'sobolev']:
            pkl_path = os.path.join(args.sweep_dir, f'{mode}_n{N}.pkl')
            if not os.path.exists(pkl_path):
                print(f"  [skip] {pkl_path}")
                continue

            print(f"  {mode:10s}  N={N:6d}  ...", end=' ', flush=True)
            model     = load_model(pkl_path)
            preds     = predict(model, params)
            met       = compute_metrics(truth, preds)
            pred_jacs = compute_emulator_jacs(model, params)
            dm        = compute_deriv_metrics(true_jacs, pred_jacs, param_names)
            print(f"rms_frac_pk={met['rms_frac']:.3e}")

            gpu_time = t_pk if mode == 'standard' else t_pk + t_jac
            row = {
                'n_train':     N,
                'mode':        mode,
                'gpu_time_s':  round(gpu_time, 2),
                'rms_frac_pk': met['rms_frac'],
            }
            for col, val in zip(jac_col, dm['rmse_per_param']):
                row[col] = float(val)
            rows.append(row)

    if not rows:
        raise SystemExit("No models evaluated — check --sweep-dir")

    # Save CSV
    csv_out = os.path.join(args.output_dir, 'scaling_sweep_n_train.csv')
    with open(csv_out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV → {csv_out}")

    # ── Organise arrays ───────────────────────────────────────────────────────

    def series(mode):
        sub = sorted([r for r in rows if r['mode'] == mode], key=lambda r: r['n_train'])
        n_arr = np.array([r['n_train']     for r in sub])
        t_arr = np.array([r['gpu_time_s']  for r in sub])
        pk    = np.array([r['rms_frac_pk'] for r in sub])
        jac   = np.array([[r[c] for c in jac_col] for r in sub])  # (N_sizes, n_params)
        return n_arr, t_arr, pk, jac

    std_n, std_t, std_pk, std_jac = series('standard')
    sob_n, sob_t, sob_pk, sob_jac = series('sobolev')

    # ── Plot 1: P(k) scaling ──────────────────────────────────────────────────

    fig, (ax_n, ax_t) = plt.subplots(1, 2, figsize=(12, 5))

    plot_pair(ax_n, std_n, std_pk, sob_n, sob_pk,
              'N_train', 'RMS fractional error  P(k)')
    plot_pair(ax_t, std_t, std_pk, sob_t, sob_pk,
              'GPU data-generation time [s]', 'RMS fractional error  P(k)')

    # Theoretical N^{-1/3} reference on the N panel
    mid = len(std_n) // 2
    ref = std_pk[mid] * (std_n / std_n[mid]) ** (-1/3)
    ax_n.loglog(std_n, ref, ':', color='gray', lw=1.2, label=r'$N^{-1/3}$ theory')
    ax_n.legend(fontsize=8)

    fig.suptitle('P(k) emulator accuracy vs training set size', fontsize=11)
    plt.tight_layout()
    out1 = os.path.join(args.output_dir, 'scaling_sweep_n_train_pk.png')
    fig.savefig(out1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot 1 → {out1}")

    # ── Plot 2: Jacobian scaling ───────────────────────────────────────────────

    fig, axes = plt.subplots(2, n_params, figsize=(18, 8))
    if n_params == 1:
        axes = axes.reshape(2, 1)

    for pi, pname in enumerate(param_names):
        for row_idx, (xs, xt, label_x) in enumerate([
            (std_n, sob_n, 'N_train'),
            (std_t, sob_t, 'GPU time [s]'),
        ]):
            ax = axes[row_idx, pi]
            plot_pair(ax,
                      xs, std_jac[:, pi],
                      xt, sob_jac[:, pi],
                      label_x, 'Jacobian RMSE' if pi == 0 else '',
                      title=pname if row_idx == 0 else None)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=6)

    fig.suptitle(r'Jacobian RMSE  $\partial\log_{10}P/\partial\theta$  '
                 r'vs training set size', fontsize=11)
    plt.tight_layout()
    out2 = os.path.join(args.output_dir, 'scaling_sweep_n_train_jac.png')
    fig.savefig(out2, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot 2 → {out2}")

    # ── Plot 3: Improvement ratio ─────────────────────────────────────────────

    common_n = np.intersect1d(std_n, sob_n)
    si = [int(np.where(std_n == n)[0][0]) for n in common_n]
    oi = [int(np.where(sob_n == n)[0][0]) for n in common_n]

    pk_ratio  = std_pk[si] / sob_pk[oi]
    jac_ratio = std_jac[si] / sob_jac[oi]   # (N_common, n_params)

    PARAM_COLORS = plt.cm.tab10(np.linspace(0, 0.9, n_params))

    fig, (ax_pk, ax_jac) = plt.subplots(1, 2, figsize=(12, 5))

    ax_pk.semilogx(common_n, pk_ratio, 'o-', color=COLORS['standard'], lw=1.8)
    ax_pk.fill_between(common_n, 1, pk_ratio, where=pk_ratio >= 1,
                       alpha=0.12, color='green')
    ax_pk.fill_between(common_n, 1, pk_ratio, where=pk_ratio < 1,
                       alpha=0.12, color='red')
    ax_pk.axhline(1, color='gray', ls='--', lw=1)
    ax_pk.set_xlabel('N_train', fontsize=9)
    ax_pk.set_ylabel('RMS error ratio  standard / sobolev', fontsize=9)
    ax_pk.set_title('P(k) improvement factor', fontsize=10)
    ax_pk.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
    ax_pk.text(0.97, 0.97, 'sobolev better ↑', transform=ax_pk.transAxes,
               ha='right', va='top', fontsize=8, color='green', alpha=0.8)

    for pi, (pname, c) in enumerate(zip(param_names, PARAM_COLORS)):
        ax_jac.semilogx(common_n, jac_ratio[:, pi], 'o-', color=c, lw=1.5,
                        label=pname)
    ax_jac.axhline(1, color='gray', ls='--', lw=1)
    ax_jac.set_xlabel('N_train', fontsize=9)
    ax_jac.set_ylabel('Jacobian RMSE ratio  standard / sobolev', fontsize=9)
    ax_jac.set_title('Jacobian improvement factor per parameter', fontsize=10)
    ax_jac.legend(fontsize=7, ncol=2)
    ax_jac.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)

    fig.suptitle('Improvement ratio standard / sobolev  '
                 '(> 1 means sobolev is more accurate)', fontsize=11)
    plt.tight_layout()
    out3 = os.path.join(args.output_dir, 'scaling_sweep_n_train_ratio.png')
    fig.savefig(out3, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot 3 → {out3}")

    print("\nDone.")


if __name__ == '__main__':
    main()
