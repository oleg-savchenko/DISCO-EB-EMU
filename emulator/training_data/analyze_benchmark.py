#!/usr/bin/env python3
"""
analyze_benchmark.py — Extrapolate benchmark results to predict P(k) generation
time for any dataset size, without re-running simulations.

Model:
    T(N, B) = compile_s[B] + max(0, ceil(N/B) - 1) * mean_batch_s[B]

compile_s   = first-batch time (JIT compilation + execution)
mean_batch_s = steady-state time per subsequent compiled batch

Both are read from benchmark_results.csv (produced by gpu_job_benchmark.sh).
"""

import argparse
import csv
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ── Data loading ─────────────────────────────────────────────────────────────

def load_csv(path):
    with open(path) as f:
        return [
            {
                'batch_size':   int(r['batch_size']),
                'compile_s':    float(r['compile_s']),
                'mean_batch_s': float(r['mean_batch_s']),
            }
            for r in csv.DictReader(f)
        ]


# ── Prediction model ──────────────────────────────────────────────────────────

def predicted_time(N, compile_s, mean_batch_s, batch_size):
    """Total wall time to generate N spectra with a given batch_size."""
    n_batches = math.ceil(N / batch_size)
    return compile_s + max(0, n_batches - 1) * mean_batch_s


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Predict P(k) generation time for any dataset size from benchmark CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--csv',
                   default='./emulator/training_data/benchmark_results.csv',
                   help='benchmark_results.csv from gpu_job_benchmark.sh')
    p.add_argument('--target-sizes', type=int, nargs='+',
                   default=[1000, 5000, 10000, 20000, 50000],
                   metavar='N', help='Target dataset sizes to predict')
    p.add_argument('--output',
                   default='./emulator/training_data/benchmark_analysis.png',
                   help='Output plot path (CSV summary saved alongside)')
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = build_parser().parse_args()
    rows    = load_csv(args.csv)
    targets = sorted(args.target_sizes)
    bsizes  = [r['batch_size'] for r in rows]

    # Predicted time and throughput: shape (n_targets, n_batch_sizes)
    T = np.array([
        [predicted_time(N, r['compile_s'], r['mean_batch_s'], r['batch_size']) for r in rows]
        for N in targets
    ])
    S = np.array(targets)[:, None] / T     # spectra/s

    # ── Console summary ───────────────────────────────────────────────────────
    print("\nPredicted total time [s]   (* = optimal batch size for that N)")
    col = 9
    header = f"{'N':>10}" + "".join(f"  {'bs='+str(b):>{col}}" for b in bsizes)
    sep    = "-" * len(header)
    print(sep); print(header); print(sep)
    for i, N in enumerate(targets):
        best = int(np.argmin(T[i]))
        cells = "".join(
            f"  {T[i,j]:>{col-1}.1f}{'*' if j == best else ' '}"
            for j in range(len(rows))
        )
        print(f"{N:>10}{cells}")

    print(f"\n{'N':>10}  {'best_bs':>8}  {'pred_time_s':>12}  {'pred_spec/s':>12}")
    print("  " + "-" * 46)
    for i, N in enumerate(targets):
        j = int(np.argmin(T[i]))
        print(f"{N:>10}  {bsizes[j]:>8}  {T[i,j]:>12.1f}  {S[i,j]:>12.1f}")

    # ── Save summary CSV ──────────────────────────────────────────────────────
    stem      = os.path.splitext(args.output)[0]
    csv_out   = stem + '.csv'
    os.makedirs(os.path.dirname(os.path.abspath(csv_out)), exist_ok=True)
    with open(csv_out, 'w') as f:
        f.write('target_N,' + ','.join(f'bs{b}_time_s' for b in bsizes)
                + ',' + ','.join(f'bs{b}_spec_per_s' for b in bsizes)
                + ',optimal_bs,optimal_time_s\n')
        for i, N in enumerate(targets):
            j = int(np.argmin(T[i]))
            times = ','.join(f'{T[i,k]:.2f}' for k in range(len(rows)))
            specs = ','.join(f'{S[i,k]:.2f}' for k in range(len(rows)))
            f.write(f'{N},{times},{specs},{bsizes[j]},{T[i,j]:.2f}\n')
    print(f"\nSummary CSV → {csv_out}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(targets)))
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(13, 5))

    for i, (N, c) in enumerate(zip(targets, colors)):
        label = f"N={N:,}"
        best  = int(np.argmin(T[i]))
        ax_t.plot(bsizes, T[i], marker='o', lw=1.5, color=c, label=label)
        ax_t.scatter([bsizes[best]], [T[i, best]], color=c, s=100, zorder=5, marker='*')
        ax_s.plot(bsizes, S[i], marker='o', lw=1.5, color=c, label=label)
        ax_s.scatter([bsizes[best]], [S[i, best]], color=c, s=100, zorder=5, marker='*')

    for ax, ylabel, title in [
        (ax_t, 'Total time [s]',       'Predicted generation time vs batch size'),
        (ax_s, 'Throughput [spec / s]', 'Predicted throughput vs batch size'),
    ]:
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Batch size'); ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, which='both', ls='--', lw=0.5)

    fig.suptitle('★ = optimal batch size per target N', fontsize=10)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot       → {args.output}")


if __name__ == '__main__':
    main()
