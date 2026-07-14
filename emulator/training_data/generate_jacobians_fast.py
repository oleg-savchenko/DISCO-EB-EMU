#!/usr/bin/env python3
"""
generate_jacobians_fast.py — Compute ∂log10P(k)/∂θ for a slice of an existing
DISCO-EB training dataset using the fast V7 method:

  * exact shared-LU Rosenbrock solver (Rodas5TransformedSharedLU) with
    diffrax ForwardMode — tangents reuse the primal LU factorisation;
  * only 3 tangent lanes (omega_b, omega_cdm, h) integrated through the ODE;
  * n_s / ln10^10As / z Jacobian columns assembled analytically.

Measured ~3.2x faster than generate_jacobians.py (0.419 vs 0.130 jac/s at
batch 32 on A100; jobs 24488012 / 24486724), with Jacobians equal to the
production ones up to solver-tolerance noise (median 1e-11, isolated-mode max
~7e-3 of column scale). See text_files/fast_jacobian_generation.md.

Same CLI, resume behaviour, and output .npz format as generate_jacobians.py.
If the input dataset already contains 'dlogPk_dtheta' (training_data_10k.npz
does), the first computed batch is validated against the stored rows and
per-column agreement is printed (--no-validate to skip).

Batch-size sweep (benchmark_jacobians_fast.py, job 24568788, A100):
    bs      8     16     32     64    128
    jac/s   0.35  0.40   0.42   0.44   0.45   (warm; compile 344..611 s)
bs=64 is the default (on the throughput plateau; 128 is <1% faster).

Typical usage:
    # First chunk (indices 0-4095), ~2.6 h on A100
    python3 generate_jacobians_fast.py

    # Full 10k in one shot, ~6.4 h
    python3 generate_jacobians_fast.py --count 10000
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import jax
import jax.numpy as jnp

import diffrax as drx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prototype_fast_jacobians import make_jac_3lane, Rodas5TransformedSharedLU

MAX_STEPS = 2048
RTOL = ATOL = 1e-4
PARAM_NAMES = ['omega_b', 'omega_cdm', 'h', 'n_s', 'lnAs', 'z']
# validation thresholds (relative to column scale) from jobs 24486724/24483225
VALIDATE_TOL = {'omega_b': 1e-2, 'omega_cdm': 1e-2, 'h': 3e-2,
                'n_s': 1e-12, 'lnAs': 1e-12, 'z': 3e-2}


def make_batched_jac(batch_size):
    """jit(vmap(V7 3-lane Jacobian)) — same wrapping as the slow path."""
    jac_single = make_jac_3lane(Rodas5TransformedSharedLU(), drx.ForwardMode(),
                                MAX_STEPS, RTOL, ATOL)
    del batch_size  # shape is set by the traced input, kept for symmetry
    return jax.jit(jax.vmap(jac_single, in_axes=(0, None)))


# ── Save helper (identical format to generate_jacobians.py) ───────────────────

def _save(output, params_slice, pks_slice, k_modes, start_idx, resume_jacs,
          new_jacs_list):
    pieces = []
    if resume_jacs is not None:
        pieces.append(resume_jacs)
    if new_jacs_list:
        pieces.append(np.concatenate(new_jacs_list, axis=0))
    all_jacs = np.concatenate(pieces, axis=0) if pieces else \
        np.empty((0, len(k_modes), 6))
    n = len(all_jacs)
    np.savez(output,
             cosmo_params_samples=params_slice[:n],
             k_modes=k_modes,
             power_spectra=pks_slice[:n],
             dlogPk_dtheta=all_jacs,
             start_idx=start_idx,
             end_idx=start_idx + n)
    return n


# ── Validation against previously stored Jacobians ───────────────────────────

def _validate(J_new, J_ref):
    """Per-column agreement, relative to the reference column scale."""
    scale = np.sqrt((J_ref ** 2).mean(axis=(0, 1))) + 1e-30
    rel = np.abs(J_new - J_ref) / scale[None, None, :]
    print("  validation vs stored Jacobians (|Δ| / column RMS):")
    ok = True
    for i, pn in enumerate(PARAM_NAMES):
        mx, md = float(rel[..., i].max()), float(np.median(rel[..., i]))
        flag = '' if mx <= VALIDATE_TOL[pn] else '   <-- EXCEEDS EXPECTED'
        ok &= mx <= VALIDATE_TOL[pn]
        print(f"    {pn:>10s}: max {mx:9.2e}  median {md:9.2e}{flag}")
    if not ok:
        print("  WARNING: some columns exceed the expected agreement with the "
              "slow-path Jacobians.\n  Expected: n_s/lnAs exact; omega-columns "
              "at solver-tolerance noise (see fast_jacobian_generation.md).")
    else:
        print("  validation OK.")


# ── ETA formatter ─────────────────────────────────────────────────────────────

def _fmt_eta(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {int(seconds % 60):02d}s"


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Fast (shared-LU + analytic columns) dlog10P/dtheta "
                    "Jacobians for a DISCO-EB dataset slice.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_10k.npz',
                   help='Input dataset with cosmo_params_samples, k_modes, '
                        'power_spectra')
    p.add_argument('--start', type=int, default=0,
                   help='First sample index in the dataset')
    p.add_argument('--count', type=int, default=4096,
                   help='Number of Jacobians to generate')
    p.add_argument('--batch-size', type=int, default=64,
                   help='vmap batch size (throughput plateaus at bs>=64 on '
                        'A100; benchmark job 24568788)')
    p.add_argument('--checkpoint-every', type=int, default=128,
                   help='Overwrite output file every N newly computed samples')
    p.add_argument('--output', default=None,
                   help='Output .npz path (default: jacobians_fast_{start}_'
                        '{end}.npz alongside --data)')
    p.add_argument('--no-validate', dest='validate', action='store_false',
                   help='Skip first-batch validation against stored Jacobians')
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = build_parser().parse_args()
    end_idx = args.start + args.count

    if args.output is None:
        data_dir = os.path.dirname(os.path.abspath(args.data))
        args.output = os.path.join(
            data_dir, f"jacobians_fast_{args.start}_{end_idx}.npz")

    d = np.load(args.data)
    N_total = len(d['cosmo_params_samples'])
    print(f"devices: {jax.devices()}")
    print(f"Loaded {N_total} cosmologies from {os.path.basename(args.data)}")

    if end_idx > N_total:
        raise ValueError(f"--start {args.start} + --count {args.count} = "
                         f"{end_idx} exceeds dataset size {N_total}")

    params_slice = d['cosmo_params_samples'][args.start:end_idx]   # (count, 6)
    pks_slice    = d['power_spectra'][args.start:end_idx]          # (count, Nk)
    k_modes      = d['k_modes']                                     # (Nk,)
    ref_jacs     = (d['dlogPk_dtheta'][args.start:end_idx]
                    if (args.validate and 'dlogPk_dtheta' in d) else None)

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

    print(f"Generating FAST Jacobians for dataset indices "
          f"{args.start}-{end_idx - 1} ({args.count} total, "
          f"bs={args.batch_size})")
    print(f"method: shared-LU + 3 ODE lanes + analytic n_s/lnAs/z  "
          f"(rtol={RTOL:g}, max_steps={MAX_STEPS})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    bs = args.batch_size
    batched_jac = make_batched_jac(bs)
    k_modes_j = jnp.asarray(k_modes)

    n_remaining   = args.count - n_done
    n_batches     = math.ceil(n_remaining / bs)
    new_jacs_list = []
    warm_times    = []
    t_start_all   = time.time()

    for batch_idx in range(n_batches):
        i_local   = n_done + batch_idx * bs
        batch_end = min(i_local + bs, args.count)
        real_n    = batch_end - i_local

        # Pad last batch to keep a constant shape (no recompilation)
        if real_n < bs:
            padded = np.concatenate(
                [params_slice[i_local:batch_end],
                 params_slice[:bs - real_n]], axis=0)
        else:
            padded = params_slice[i_local:batch_end]

        t0 = time.time()
        J = batched_jac(jnp.asarray(padded), k_modes_j)
        J.block_until_ready()
        batch_s = time.time() - t0

        new_jacs_list.append(np.array(J[:real_n]))

        # ── timing report ────────────────────────────────────────────────────
        n_new   = sum(len(x) for x in new_jacs_list)
        n_total = n_done + n_new
        if batch_idx == 0:
            print(f"{'warm-up (compile+run)':>25}  ({n_total:5d}/{args.count} "
                  f"done)  {batch_s:7.1f} s", flush=True)
            if ref_jacs is not None:
                _validate(new_jacs_list[0], ref_jacs[i_local:i_local + real_n])
        else:
            warm_times.append(batch_s)
            mean_s   = float(np.mean(warm_times))
            jac_s    = bs / mean_s
            remaining = n_batches - batch_idx - 1
            eta_s    = remaining * mean_s
            finish   = datetime.now() + timedelta(seconds=eta_s)
            print(f"{f'batch {batch_idx + 1}/{n_batches}':>25}  "
                  f"({n_total:5d}/{args.count} done)  "
                  f"{batch_s:7.1f} s/batch  "
                  f"mean {mean_s:6.1f} s  "
                  f"{jac_s:5.2f} jac/s  "
                  f"ETA {_fmt_eta(eta_s):>8s}  "
                  f"(~{finish.strftime('%H:%M')})", flush=True)

        # Checkpoint when crossing a checkpoint_every boundary
        n_prev = n_new - real_n
        if (n_new // args.checkpoint_every) > (n_prev // args.checkpoint_every):
            n_saved = _save(args.output, params_slice, pks_slice, k_modes,
                            args.start, resume_jacs, new_jacs_list)
            print(f"  -> checkpoint saved ({n_saved} done): {args.output}",
                  flush=True)

    # Final save + summary
    n_saved = _save(args.output, params_slice, pks_slice, k_modes,
                    args.start, resume_jacs, new_jacs_list)
    total_s = time.time() - t_start_all
    n_new   = sum(len(x) for x in new_jacs_list)
    print(f"\nDone. {n_saved} Jacobians saved -> {args.output}")
    print(f"Total wall time     : {_fmt_eta(total_s)}  ({total_s:.0f} s)")
    if warm_times:
        print(f"Mean warm batch     : {np.mean(warm_times):.1f} s "
              f"({bs / np.mean(warm_times):.3f} jac/s)")
    print(f"Effective throughput: {n_new / total_s:.3f} jac/s "
          f"(incl. compile)", flush=True)


if __name__ == '__main__':
    main()
