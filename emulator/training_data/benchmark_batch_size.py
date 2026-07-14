#!/usr/bin/env python3
"""
benchmark_batch_size.py — Benchmark jit+vmap(DISCO-EB P(k)) across batch sizes and
extrapolate how long it would take to generate P(k) for N cosmologies.

Runs exactly 2 batches per batch size (1 JIT warm-up + 1 timed).
After each batch size completes, all results collected so far are flushed to
disk so a partial run stays usable if the GPU time limit is hit.
"""

import argparse
import csv
import math
import os
import sys
import time

# Use on-demand GPU allocation instead of a pre-reserved pool.  The default BFC
# allocator pre-allocates ~75% of VRAM and then sub-allocates from that pool; after
# running many batch sizes in sequence the pool fragments and large (>30 GB for
# bs=512) contiguous allocations fail even though total free VRAM is sufficient.
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import jax

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import DEFAULT_BOUNDS, generate_lhs_samples, _compute_matter_power_impl


# ── Prediction model ──────────────────────────────────────────────────────────

def predicted_time(N, compile_s, mean_batch_s, batch_size):
    """Total wall time to generate N spectra at a given batch_size."""
    n_batches = math.ceil(N / batch_size)
    return compile_s + max(0, n_batches - 1) * mean_batch_s


# ── Incremental save ──────────────────────────────────────────────────────────

def save_results(results, targets, out_csv):
    """Write raw timing CSV, throughput plot, and analysis outputs for all
    results collected so far.  Called after every batch size completes."""
    stem    = os.path.splitext(out_csv)[0]
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    os.makedirs(out_dir, exist_ok=True)

    # ── Raw timing CSV ────────────────────────────────────────────────────────
    fieldnames = ['batch_size', 'compile_s', 'mean_batch_s', 'spectra_per_s']
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # ── Throughput plot ───────────────────────────────────────────────────────
    bs_arr = [r['batch_size']    for r in results]
    tp_arr = [r['spectra_per_s'] for r in results]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(bs_arr, tp_arr, marker='o', lw=1.5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Batch size')
    ax.set_ylabel('Throughput [spectra / s]')
    ax.set_title('DISCO-EB P(k) throughput vs batch size')
    ax.grid(True, which='both', ls='--', lw=0.5)
    best = max(results, key=lambda r: r['spectra_per_s'])
    ax.axvline(best['batch_size'], ls=':', color='red', lw=1,
               label=f"peak bs={best['batch_size']} ({best['spectra_per_s']:.1f} spec/s)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{stem}.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Analysis (extrapolation) ──────────────────────────────────────────────
    bsizes = [r['batch_size'] for r in results]
    T = np.array([
        [predicted_time(N, r['compile_s'], r['mean_batch_s'], r['batch_size'])
         for r in results]
        for N in targets
    ])
    S = np.array(targets)[:, None] / T     # spec/s per (N, batch_size)

    # Analysis CSV
    analysis_csv = f"{stem}_analysis.csv"
    with open(analysis_csv, 'w') as f:
        f.write('target_N'
                + ',' + ','.join(f'bs{b}_time_s'     for b in bsizes)
                + ',' + ','.join(f'bs{b}_spec_per_s' for b in bsizes)
                + ',optimal_bs,optimal_time_s\n')
        for i, N in enumerate(targets):
            j     = int(np.argmin(T[i]))
            times = ','.join(f'{T[i, k]:.2f}' for k in range(len(results)))
            specs = ','.join(f'{S[i, k]:.2f}' for k in range(len(results)))
            f.write(f'{N},{times},{specs},{bsizes[j]},{T[i, j]:.2f}\n')

    # Analysis plot (2-panel: predicted time + throughput)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(targets)))
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(13, 5))
    for i, (N, c) in enumerate(zip(targets, colors)):
        label  = f"N={N:,}"
        best_i = int(np.argmin(T[i]))
        ax_t.plot(bsizes, T[i], marker='o', lw=1.5, color=c, label=label)
        ax_t.scatter([bsizes[best_i]], [T[i, best_i]],
                     color=c, s=100, zorder=5, marker='*')
        ax_s.plot(bsizes, S[i], marker='o', lw=1.5, color=c, label=label)
        ax_s.scatter([bsizes[best_i]], [S[i, best_i]],
                     color=c, s=100, zorder=5, marker='*')
    for ax, ylabel, title in [
        (ax_t, 'Total time [s]',        'Predicted P(k) generation time'),
        (ax_s, 'Throughput [spec / s]', 'Predicted throughput vs batch size'),
    ]:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Batch size')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, which='both', ls='--', lw=0.5)
    fig.suptitle('★ = optimal batch size per target N', fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{stem}_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Benchmark jit+vmap(DISCO-EB P(k)) and extrapolate generation time.")
    p.add_argument('--sizes', type=int, nargs='+',
                   default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                   help='Batch sizes to sweep')
    p.add_argument('--target-sizes', type=int, nargs='+',
                   default=[1000, 5000, 10000, 20000, 50000],
                   metavar='N', help='Target dataset sizes to extrapolate to')
    p.add_argument('--num-k',  type=int,   default=420)
    p.add_argument('--k-min',  type=float, default=1e-5)
    p.add_argument('--k-max',  type=float, default=10.0)
    p.add_argument('--seed',   type=int,   default=42)
    p.add_argument('--output',
                   default='./emulator/training_data/benchmark_results.csv')
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args    = build_parser().parse_args()
    sizes   = sorted(args.sizes)
    targets = sorted(args.target_sizes)

    k_modes = np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.num_k)

    # Warm-up pool: samples[0:max_bs]
    # Timed pool:   samples[max_bs:2*max_bs]
    max_bs       = max(sizes)
    total_needed = 2 * max_bs
    print(f"Generating {total_needed} LHS samples...", flush=True)
    samples = generate_lhs_samples(total_needed, DEFAULT_BOUNDS, seed=args.seed)

    print(f"\n{'bs':>6}  {'compile(s)':>11}  {'mean_batch(s)':>14}  {'spec/s':>10}",
          flush=True)
    print("-" * 50)

    results = []
    for bs in sizes:
        # Fresh jit+vmap per batch size (different shape → different XLA kernel)
        batched_fn = jax.jit(jax.vmap(_compute_matter_power_impl, in_axes=(0, None)))

        # Batch 1 — warm-up (JIT compile + execution)
        t0 = time.time()
        Pk, _ = batched_fn(samples[:bs], k_modes)
        Pk.block_until_ready()
        compile_s = time.time() - t0

        # Batch 2 — timed (compiled path only)
        t0 = time.time()
        Pk, _ = batched_fn(samples[max_bs : max_bs + bs], k_modes)
        Pk.block_until_ready()
        mean_batch_s = time.time() - t0

        spectra_per_s = bs / mean_batch_s

        print(f"{bs:>6}  {compile_s:>11.1f}  {mean_batch_s:>14.4f}  {spectra_per_s:>10.2f}",
              flush=True)

        results.append(dict(batch_size=bs,
                            compile_s=round(compile_s, 2),
                            mean_batch_s=round(mean_batch_s, 4),
                            spectra_per_s=round(spectra_per_s, 2)))

        save_results(results, targets, args.output)

        # Free compiled XLA kernels so their device buffers can be reclaimed before
        # the next (larger) batch size allocates its own computation graph.
        jax.clear_caches()

    # ── Console analysis table ────────────────────────────────────────────────
    bsizes = [r['batch_size'] for r in results]
    T = np.array([
        [predicted_time(N, r['compile_s'], r['mean_batch_s'], r['batch_size'])
         for r in results]
        for N in targets
    ])

    print("\nPredicted total time [s]   (* = optimal batch size for that N)")
    col    = 9
    header = f"{'N':>10}" + "".join(f"  {'bs='+str(b):>{col}}" for b in bsizes)
    sep    = "-" * len(header)
    print(sep); print(header); print(sep)
    for i, N in enumerate(targets):
        best  = int(np.argmin(T[i]))
        cells = "".join(
            f"  {T[i, j]:>{col-1}.1f}{'*' if j == best else ' '}"
            for j in range(len(results))
        )
        print(f"{N:>10}{cells}")

    print(f"\n{'N':>10}  {'best_bs':>8}  {'pred_time_s':>12}  {'spec/s':>10}")
    print("  " + "-" * 44)
    for i, N in enumerate(targets):
        j     = int(np.argmin(T[i]))
        S_opt = N / T[i, j]
        print(f"{N:>10}  {bsizes[j]:>8}  {T[i, j]:>12.1f}  {S_opt:>10.1f}")

    stem = os.path.splitext(args.output)[0]
    print(f"\nCSV           → {args.output}")
    print(f"Plot          → {stem}.png")
    print(f"Analysis CSV  → {stem}_analysis.csv")
    print(f"Analysis plot → {stem}_analysis.png")


if __name__ == '__main__':
    main()
