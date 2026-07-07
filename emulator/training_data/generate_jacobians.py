#!/usr/bin/env python3
"""
generate_jacobians.py — Compute ∂log10P(k)/∂θ for a slice of an existing
DISCO-EB training dataset. Supports sequential partial runs and auto-resumes
from a partially completed output file.

Typical usage:
    # First chunk (indices 0–4095), ~8.3 h on A100
    python3 generate_jacobians.py

    # Next chunk
    python3 generate_jacobians.py --start 4096

    # Full 10k in one shot
    python3 generate_jacobians.py --count 10000
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import _compute_matter_power_impl


# ── Core JAX function ─────────────────────────────────────────────────────────

def _log_pk_impl(cosmo_params, k_modes):
    Pk, _ = _compute_matter_power_impl(cosmo_params, k_modes)
    return jnp.log10(Pk + 1e-30)


_jac_single = jax.jacfwd(_log_pk_impl, argnums=0)  # (N_k, 6) per sample


# ── Save helper ───────────────────────────────────────────────────────────────

def _save(output, params_slice, pks_slice, k_modes, start_idx, resume_jacs, new_jacs_list):
    """Write all Jacobians (resumed + newly computed) to output file."""
    pieces = []
    if resume_jacs is not None:
        pieces.append(resume_jacs)
    if new_jacs_list:
        pieces.append(np.concatenate(new_jacs_list, axis=0))
    all_jacs = np.concatenate(pieces, axis=0) if pieces else np.empty((0, len(k_modes), 6))
    n = len(all_jacs)
    np.savez(output,
             cosmo_params_samples=params_slice[:n],
             k_modes=k_modes,
             power_spectra=pks_slice[:n],
             dlogPk_dtheta=all_jacs,
             start_idx=start_idx,
             end_idx=start_idx + n)
    return n


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Compute dlog10P(k)/dtheta Jacobians for a DISCO-EB dataset slice.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_10k.npz',
                   help='Input dataset with cosmo_params_samples, k_modes, power_spectra')
    p.add_argument('--start', type=int, default=0,
                   help='First sample index in the dataset')
    p.add_argument('--count', type=int, default=4096,
                   help='Number of Jacobians to generate')
    p.add_argument('--batch-size', type=int, default=8,
                   help='vmap batch size (bs=8 is optimal on A100 per benchmark)')
    p.add_argument('--checkpoint-every', type=int, default=128,
                   help='Overwrite output file every N newly computed samples')
    p.add_argument('--output', default=None,
                   help='Output .npz path (default: jacobians_{start}_{end}.npz '
                        'alongside --data)')
    return p


# ── ETA formatter ─────────────────────────────────────────────────────────────

def _fmt_eta(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h}h {m:02d}m" if h else f"{m}m"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = build_parser().parse_args()

    end_idx = args.start + args.count

    # Default output path: alongside the input file
    if args.output is None:
        data_dir = os.path.dirname(os.path.abspath(args.data))
        args.output = os.path.join(data_dir,
                                   f"jacobians_{args.start}_{end_idx}.npz")

    # Load dataset
    d      = np.load(args.data)
    N_total = len(d['cosmo_params_samples'])
    print(f"Loaded {N_total} cosmologies from {os.path.basename(args.data)}")

    if end_idx > N_total:
        raise ValueError(
            f"--start {args.start} + --count {args.count} = {end_idx} "
            f"exceeds dataset size {N_total}")

    params_slice = d['cosmo_params_samples'][args.start : end_idx]   # (count, 6)
    pks_slice    = d['power_spectra']        [args.start : end_idx]   # (count, N_k)
    k_modes      = d['k_modes']                                        # (N_k,)

    # Resume check
    resume_jacs = None
    n_done = 0
    if os.path.exists(args.output):
        prev = np.load(args.output)
        if 'dlogPk_dtheta' in prev:
            resume_jacs = prev['dlogPk_dtheta']
            n_done = len(resume_jacs)
            print(f"Resuming: {n_done} already done, "
                  f"{args.count - n_done} remaining")

    if n_done >= args.count:
        print("All Jacobians already computed. Nothing to do.")
        return

    print(f"Generating Jacobians for dataset indices {args.start}–{end_idx - 1} "
          f"({args.count} total, bs={args.batch_size})")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # Build batched jacfwd — compiled once for fixed batch size
    bs = args.batch_size
    batched_jac = jax.jit(jax.vmap(_jac_single, in_axes=(0, None)))

    n_remaining = args.count - n_done
    n_batches   = math.ceil(n_remaining / bs)
    new_jacs_list = []

    for batch_idx in range(n_batches):
        i_local   = n_done + batch_idx * bs
        batch_end = min(i_local + bs, args.count)
        real_n    = batch_end - i_local

        # Pad last batch to keep constant batch shape and avoid recompilation
        if real_n < bs:
            padded = np.concatenate(
                [params_slice[i_local:batch_end],
                 params_slice[:bs - real_n]], axis=0)
        else:
            padded = params_slice[i_local:batch_end]

        t0 = time.time()
        J = batched_jac(padded, k_modes)
        J.block_until_ready()
        batch_s = time.time() - t0

        new_jacs_list.append(np.array(J[:real_n]))

        n_new      = sum(len(x) for x in new_jacs_list)
        n_total    = n_done + n_new
        remaining  = n_batches - batch_idx - 1
        eta_str    = _fmt_eta(remaining * batch_s) if remaining > 0 else "done"
        label      = "warm-up" if batch_idx == 0 else f"batch {batch_idx + 1}/{n_batches}"
        print(f"{label:>25}  ({n_total:5d}/{args.count} done)  "
              f"{batch_s:6.1f} s/batch  ETA {eta_str}", flush=True)

        # Checkpoint when crossing a checkpoint_every boundary
        n_prev = n_new - real_n
        if (n_new // args.checkpoint_every) > (n_prev // args.checkpoint_every):
            n_saved = _save(args.output, params_slice, pks_slice, k_modes,
                            args.start, resume_jacs, new_jacs_list)
            print(f"  → checkpoint saved ({n_saved} done): {args.output}", flush=True)

    # Final save
    n_saved = _save(args.output, params_slice, pks_slice, k_modes,
                    args.start, resume_jacs, new_jacs_list)
    print(f"\nDone. {n_saved} Jacobians saved → {args.output}")


if __name__ == '__main__':
    main()
