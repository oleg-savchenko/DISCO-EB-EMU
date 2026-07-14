#!/usr/bin/env python3
"""
benchmark_jacobians_fast.py — Benchmark the FAST V7 Jacobian generator
(shared-LU solver + 3 ODE lanes + analytic n_s/lnAs/z columns, see
generate_jacobians_fast.py and text_files/fast_jacobian_generation.md)
across batch sizes and extrapolate total generation time.

Timing convention per batch size (identical to benchmark_jacobians.py):
  batch 1 — warm-up: JIT compile + one execution  -> compile_s
  batch 2 — different samples, compiled path only -> mean_batch_s

Outputs (same format as the slow benchmark, so the same analysis tooling and
predicted_time() model apply):
  benchmark_jacobians_fast.csv           batch_size,compile_s,mean_batch_s,jacs_per_s
  benchmark_jacobians_fast.png           throughput vs batch size
  benchmark_jacobians_fast_analysis.csv  predicted total time per target N
  benchmark_jacobians_fast_analysis.png

Usage:
    python3 emulator/training_data/benchmark_jacobians_fast.py
    sbatch emulator/training_data/gpu_job_benchmark_jacobians_fast.sh --sizes 16 32 64
"""

import argparse
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

import diffrax as drx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import generate_lhs_samples, DEFAULT_BOUNDS
from benchmark_jacobians import predicted_time, save_results
from generate_jacobians_fast import make_batched_jac, MAX_STEPS, RTOL


def build_parser():
    p = argparse.ArgumentParser(
        description="Benchmark the fast (shared-LU + analytic columns) "
                    "Jacobian generator and extrapolate generation time.")
    p.add_argument('--sizes', type=int, nargs='+', default=[8, 16, 32, 64, 128],
                   help='Batch sizes to sweep')
    p.add_argument('--target-sizes', type=int, nargs='+',
                   default=[1000, 5000, 10000, 20000, 50000],
                   metavar='N', help='Target dataset sizes to extrapolate to')
    p.add_argument('--num-k',  type=int,   default=420)
    p.add_argument('--k-min',  type=float, default=1e-5)
    p.add_argument('--k-max',  type=float, default=10.0)
    p.add_argument('--seed',   type=int,   default=42)
    p.add_argument('--output',
                   default='./emulator/training_data/benchmark_jacobians_fast.csv')
    return p


def main():
    args    = build_parser().parse_args()
    sizes   = sorted(args.sizes)
    targets = sorted(args.target_sizes)

    print(f"devices: {jax.devices()}")
    print(f"method: shared-LU + 3 ODE lanes + analytic n_s/lnAs/z  "
          f"(rtol={RTOL:g}, max_steps={MAX_STEPS})")

    k_modes = jnp.asarray(
        np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.num_k))

    # Warm-up pool: samples[0:max_bs];  timed pool: samples[max_bs:2*max_bs]
    max_bs       = max(sizes)
    total_needed = 2 * max_bs
    print(f"Generating {total_needed} LHS samples...", flush=True)
    samples = jnp.asarray(
        generate_lhs_samples(total_needed, DEFAULT_BOUNDS, seed=args.seed))

    print(f"\n{'bs':>6}  {'compile(s)':>11}  {'mean_batch(s)':>14}  {'jac/s':>10}",
          flush=True)
    print("-" * 50)

    results = []
    for bs in sizes:
        # Fresh jit per batch size (different shape -> different executable)
        batched_jac = make_batched_jac(bs)

        # Batch 1 — warm-up (JIT compile + execution)
        t0 = time.time()
        J = batched_jac(samples[:bs], k_modes)
        J.block_until_ready()
        compile_s = time.time() - t0

        # Batch 2 — timed (compiled path only, different samples)
        t0 = time.time()
        J = batched_jac(samples[max_bs:max_bs + bs], k_modes)
        J.block_until_ready()
        mean_batch_s = time.time() - t0

        jacs_per_s = bs / mean_batch_s
        print(f"{bs:>6}  {compile_s:>11.1f}  {mean_batch_s:>14.4f}  "
              f"{jacs_per_s:>10.2f}", flush=True)

        results.append(dict(batch_size=bs,
                            compile_s=round(compile_s, 2),
                            mean_batch_s=round(mean_batch_s, 4),
                            jacs_per_s=round(jacs_per_s, 2)))

        # Incremental save (CSV + plots + extrapolation analysis)
        save_results(results, targets, args.output)

    # Console extrapolation table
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
            f"  {T[i, k]:>{col - 1}.0f}{'*' if k == best else ' '}"
            for k in range(len(results)))
        print(f"{N:>10}" + cells)
    print(sep)
    print(f"\nResults -> {args.output}", flush=True)


if __name__ == '__main__':
    main()
