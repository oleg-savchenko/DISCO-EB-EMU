import argparse
import csv
import os
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import jax

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import DEFAULT_BOUNDS, generate_lhs_samples, _compute_matter_power_impl


def build_parser():
    p = argparse.ArgumentParser(
        description="Sweep batch sizes and measure DISCO-EB throughput on GPU.")
    p.add_argument('--sizes', type=int, nargs='+',
                   default=[1, 2, 4, 8, 16, 32, 64, 128])#, 256, 512])
    p.add_argument('--total-sims', type=int, default=512,
                   help="Fixed number of cosmologies timed per batch size")
    p.add_argument('--num-k',  type=int,   default=420)
    p.add_argument('--k-min',  type=float, default=1e-5)
    p.add_argument('--k-max',  type=float, default=10.0)
    p.add_argument('--seed',   type=int,   default=42)
    p.add_argument('--output',
                   default='./emulator/training_data/benchmark_results.csv')
    return p


def main():
    args = build_parser().parse_args()
    sizes = sorted(args.sizes)

    k_modes = np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.num_k)

    # Pool: warm-up uses up to max(sizes) samples; timing uses total_sims samples.
    # Offset timing slices by max(sizes) so they never overlap with warm-up samples.
    max_bs = max(sizes)
    total_needed = max_bs + args.total_sims
    print(f"Generating {total_needed} LHS samples for sweep...", flush=True)
    samples = generate_lhs_samples(total_needed, DEFAULT_BOUNDS, seed=args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n{'bs':>6}  {'n_rep':>6}  {'compile(s)':>11}  {'total(s)':>10}  "
          f"{'per_batch(s)':>13}  {'spec/s':>10}", flush=True)
    print("-" * 68)

    results = []
    for bs in sizes:
        n_full      = args.total_sims // bs
        n_remainder = args.total_sims % bs
        n_batches   = n_full + (1 if n_remainder else 0)

        # Build a fresh jit(vmap) for this batch size — different shape = different kernel
        batched_fn = jax.jit(jax.vmap(_compute_matter_power_impl, in_axes=(0, None)))

        # Warm-up / compilation (uses first bs samples from the warm-up pool [0:max_bs])
        t0 = time.time()
        Pk, _ = batched_fn(samples[:bs], k_modes)
        Pk.block_until_ready()
        compile_time = time.time() - t0

        # Timed run: n_full full batches + optional padded remainder batch
        # Timing pool starts at index max_bs to avoid overlap with warm-up samples.
        batch_times = []

        for r in range(n_full):
            offset = max_bs + r * bs
            chunk = samples[offset : offset + bs]
            t0 = time.time()
            Pk, _ = batched_fn(chunk, k_modes)
            Pk.block_until_ready()
            batch_times.append(time.time() - t0)

        if n_remainder:
            offset = max_bs + n_full * bs
            last = samples[offset : offset + n_remainder]
            # Pad to bs using warm-up pool samples (separate from timing pool)
            padded = np.concatenate([last, samples[:bs - n_remainder]], axis=0)
            t0 = time.time()
            Pk_padded, _ = batched_fn(padded, k_modes)
            Pk_padded.block_until_ready()
            batch_times.append(time.time() - t0)

        total_time = sum(batch_times)
        mean_batch = np.mean(batch_times)
        throughput = args.total_sims / total_time

        print(f"{bs:>6}  {n_batches:>6}  {compile_time:>11.1f}  {total_time:>10.2f}  "
              f"{mean_batch:>13.4f}  {throughput:>10.1f}", flush=True)
        results.append(dict(batch_size=bs,
                            n_batches=n_batches,
                            compile_s=round(compile_time, 2),
                            total_s=round(total_time, 3),
                            mean_batch_s=round(mean_batch, 4),
                            spectra_per_s=round(throughput, 2)))

    # Save CSV
    fieldnames = ['batch_size', 'n_batches', 'compile_s',
                  'total_s', 'mean_batch_s', 'spectra_per_s']
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults → {args.output}")

    # Plot throughput vs batch_size
    stem = os.path.splitext(args.output)[0]
    fig, ax = plt.subplots(figsize=(7, 5))
    bs_arr = [r['batch_size']    for r in results]
    tp_arr = [r['spectra_per_s'] for r in results]
    ax.plot(bs_arr, tp_arr, marker='o', lw=1.5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Batch size')
    ax.set_ylabel('Throughput [spectra / s]')
    ax.set_title('DISCO-EB P(k) throughput vs batch size')
    ax.grid(True, which='both', ls='--', lw=0.5)
    # Annotate peak
    best = max(results, key=lambda r: r['spectra_per_s'])
    ax.axvline(best['batch_size'], ls=':', color='red', lw=1,
               label=f"peak bs={best['batch_size']} ({best['spectra_per_s']:.0f} spec/s)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{stem}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot    → {stem}.png")


if __name__ == '__main__':
    main()
