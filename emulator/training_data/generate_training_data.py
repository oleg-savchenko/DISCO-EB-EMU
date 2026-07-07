import argparse
import os
import sys
import time
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for cluster/SLURM runs
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import (DEFAULT_BOUNDS, generate_lhs_samples,
                   compute_matter_power, compute_matter_power_batched,
                   plot_power_spectra, plot_lhs_samples)


def build_parser():
    p = argparse.ArgumentParser(
        description="Generate DISCO-EB training data via Latin Hypercube sampling.")
    p.add_argument('--num-samples', type=int,   default=10_000)
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--batch-size',  type=int,   default=500)
    p.add_argument('--output', default='./emulator/training_data/training_data_disco_eb_custom_k.npz')
    p.add_argument('--k-min',  type=float, default=1e-5)
    p.add_argument('--k-max',  type=float, default=10.0)
    p.add_argument('--num-k',  type=int,   default=420)
    for name, (lo, hi) in zip(['ob-h2', 'omc-h2', 'h', 'ns', 'lnas', 'z'], DEFAULT_BOUNDS):
        p.add_argument(f'--{name}-min', type=float, default=float(lo))
        p.add_argument(f'--{name}-max', type=float, default=float(hi))
    return p


def main():
    args = build_parser().parse_args()

    bounds = np.array([
        [args.ob_h2_min,  args.ob_h2_max ],
        [args.omc_h2_min, args.omc_h2_max],
        [args.h_min,      args.h_max     ],
        [args.ns_min,     args.ns_max    ],
        [args.lnas_min,   args.lnas_max  ],
        [args.z_min,      args.z_max     ],
    ])
    k_modes = np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.num_k)
    cosmo_params_samples = generate_lhs_samples(args.num_samples, bounds, seed=args.seed)
    print(f"Generated {args.num_samples} LHS samples  |  "
          f"k: [{args.k_min:.1e}, {args.k_max:.1e}]  |  {args.num_k} modes")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size

    print(f"Warm-up: batched JIT (batch_size={args.batch_size})...", flush=True)
    t0 = time.time()
    Pk_first, _ = compute_matter_power_batched(cosmo_params_samples[:args.batch_size], k_modes)
    Pk_first.block_until_ready()
    print(f"  done in {time.time() - t0:.1f}s  [batch 1/{num_batches}]")

    Pks = [Pk_first]
    t_batch = time.time()
    for i in range(1, num_batches):
        start = i * args.batch_size
        end   = min(start + args.batch_size, args.num_samples)
        n_last = end - start
        print(f"Batch {i + 1}/{num_batches}  samples {start}–{end - 1}", flush=True)
        if n_last < args.batch_size:
            # Pad to batch_size to avoid recompilation for the short final batch
            n_pad = args.batch_size - n_last
            padded = np.concatenate(
                [cosmo_params_samples[start:end], cosmo_params_samples[:n_pad]], axis=0
            )
            Pk_padded, _ = compute_matter_power_batched(padded, k_modes)
            Pk_batch = Pk_padded[:n_last]
        else:
            Pk_batch, _ = compute_matter_power_batched(cosmo_params_samples[start:end], k_modes)
        Pks.append(Pk_batch)
    power_spectra = np.array(jnp.concatenate(Pks, axis=0))  # blocking host transfer
    print(f"Finished {args.num_samples} spectra in {time.time() - t_batch:.1f}s")
    np.savez(args.output,
             cosmo_params_samples=cosmo_params_samples,
             k_modes=k_modes,
             power_spectra=power_spectra)
    print(f"Saved → {args.output}")

    stem = os.path.splitext(args.output)[0]
    plot_lhs_samples(cosmo_params_samples, output=f"{stem}_lhs.png")
    plot_power_spectra(k_modes, power_spectra, output=f"{stem}_pks.png")
    print(f"Plots  → {stem}_lhs.png, {stem}_pks.png")


if __name__ == '__main__':
    main()
