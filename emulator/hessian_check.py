#!/usr/bin/env python3
"""
hessian_check.py — De-risking test for Sobolev-2 (Hessian) training.

Question: are the second derivatives ∂²log10P/∂θi∂θj of the existing emulators
(trained on values only, or values+Jacobians) already accurate — or would
Hessian supervision add something?

What it does:
  1. Computes ground-truth Hessians (and Jacobians) through DISCO-EB with
     nested jax.jacfwd on a subsampled k-grid, for --count test cosmologies.
     This is the expensive part (~1-3 min/cosmology on A100 after a long
     compile); progress is checkpointed per cosmology and auto-resumes.
  2. Computes jacfwd(jacfwd(model)) for each --models pickle (train.py /
     train_sobolev.py / jax_nn.py tuple formats via evaluate_sobolev.load_model)
     and reports per-entry relative errors of H alongside J errors for context.
  3. Optionally cross-checks the nested-AD truth against central finite
     differences of the DISCO-EB Jacobian for the first cosmology (--fd-check).

Also prints the analytic-structure entries of the truth as a sanity check:
H[n_s,n_s], H[lnAs,*] should be ~0 and H[n_s,h] ≈ 1/(h ln10) — 11 of the 21
unique Hessian entries are known in closed form (see
text_files/analytic_factorization.md).

Typical usage (GPU):
    python3 emulator/hessian_check.py --count 16 --nk-sub 60
"""

import argparse
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import _compute_matter_power_impl, COSMO_PARAM_NAMES
from evaluate_sobolev import load_model

LN10 = float(np.log(10.0))
NP6 = len(COSMO_PARAM_NAMES)


# ── Ground truth through DISCO-EB ────────────────────────────────────────────

def _log_pk(cosmo6, k_h):
    Pk, _ = _compute_matter_power_impl(cosmo6, k_h)
    return jnp.log10(Pk + 1e-30)


def make_truth_fns(k_h):
    jac = jax.jit(lambda c: jax.jacfwd(_log_pk, argnums=0)(c, k_h))
    hess = jax.jit(lambda c: jax.jacfwd(
        jax.jacfwd(_log_pk, argnums=0), argnums=0)(c, k_h))
    return jac, hess


def fd_hessian(cosmo6, k_h, jac_fn, rel_eps=1e-2):
    """Central FD of the DISCO-EB Jacobian — sanity check on nested AD."""
    cols = []
    for i in range(NP6):
        eps = rel_eps * max(abs(float(cosmo6[i])), 0.1)
        e = jnp.zeros(NP6).at[i].set(eps)
        cols.append((jac_fn(cosmo6 + e) - jac_fn(cosmo6 - e)) / (2 * eps))
    return jnp.stack(cols, axis=-1)          # (Nk, 6, 6)


# ── Emulator Hessians ─────────────────────────────────────────────────────────

def emulator_derivs(model, cosmos):
    """Return (J_emu, H_emu) of the model in log10P space.
    J: (n, Nk, 6); H: (n, Nk, 6, 6)."""
    if not model['log_transform']:
        raise SystemExit("model must be log-transform trained "
                         "(otherwise its output space is linear P)")
    fwd = model['_forward']
    w, h = model['weights'], model['h_params']
    pm, ps = model['param_mean'], model['param_std']
    fm, fs = model['feat_mean'], model['feat_std']

    def f(x):
        return fwd(w, h, pm, ps, fm, fs, x)

    J = jax.jit(jax.vmap(jax.jacfwd(f)))(cosmos)
    H = jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(f))))(cosmos)
    return np.array(J), np.array(H)


# ── Metrics ───────────────────────────────────────────────────────────────────

def report(name, D_emu, D_true, param_names):
    """Relative-to-entry-scale errors. Works for J (…,6) and H (…,6,6)."""
    lead = tuple(range(D_true.ndim - (1 if D_true.ndim == 3 else 2)))
    scale = np.sqrt((D_true ** 2).mean(axis=lead))          # (6,) or (6,6)
    scale = np.maximum(scale, 1e-12)
    rel = np.abs(D_emu - D_true) / scale

    if D_true.ndim == 3:                                     # Jacobian
        print(f"\n  {name} — Jacobian, error relative to column RMS "
              f"(median / p95):")
        for i, pn in enumerate(param_names):
            print(f"    {pn:>10s}: {np.median(rel[..., i]):9.2e} / "
                  f"{np.percentile(rel[..., i], 95):9.2e}")
        print(f"    overall median: {np.median(rel):.2e}")
        return float(np.median(rel))

    print(f"\n  {name} — Hessian, median error relative to entry RMS "
          f"(upper triangle):")
    hdr = "            " + "".join(f"{pn[:9]:>11s}" for pn in param_names)
    print(hdr)
    for i, pn in enumerate(param_names):
        cells = []
        for j in range(NP6):
            cells.append(f"{np.median(rel[..., i, j]):11.1e}" if j >= i
                         else " " * 11)
        print(f"    {pn[:9]:>7s} " + "".join(cells))
    print(f"    overall median: {np.median(rel):.2e}   p95: "
          f"{np.percentile(rel, 95):.2e}")
    return float(np.median(rel))


def show_analytic_structure(H_true, cosmos, param_names):
    """The 11 closed-form entries: everything involving n_s/lnAs."""
    i_ns, i_as, i_h = 3, 4, 2
    rms_all = np.sqrt((H_true ** 2).mean())
    z_pairs = [(i_as, j) for j in range(NP6)] + [(i_ns, i_ns)] + \
              [(i_ns, j) for j in (0, 1, 5)]
    worst = max(np.abs(H_true[..., i, j]).max() for i, j in z_pairs)
    pred = 1.0 / (np.asarray(cosmos)[:, i_h] * LN10)         # H[n_s, h]
    got = H_true[..., i_ns, i_h].mean(axis=1)
    print("\nAnalytic-structure check of the truth "
          "(see analytic_factorization.md):")
    print(f"  entries that must vanish (lnAs row, n_s^2, n_s×(ob,oc,z)): "
          f"max |H| = {worst:.2e}  (overall H RMS = {rms_all:.2e})")
    print(f"  H[n_s, h] vs 1/(h ln10): max rel diff = "
          f"{np.max(np.abs(got / pred - 1.0)):.2e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Compare emulator Hessians against DISCO-EB ground truth.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_disco_eb_custom_k.npz',
                   help='Test dataset (cosmologies are taken from the start)')
    p.add_argument('--count', type=int, default=16,
                   help='Number of cosmologies for the ground truth')
    p.add_argument('--nk-sub', type=int, default=60,
                   help='Number of k-modes (uniform subsample of the grid) '
                        'for the expensive truth computation')
    p.add_argument('--models', nargs='+',
                   default=['./emulator/runs/sweep_n_train/sobolev_n10000.pkl',
                            './emulator/runs/sweep_n_train/standard_n10000.pkl'])
    p.add_argument('--output-dir', default='./emulator/runs/hessian_check')
    p.add_argument('--fd-check', action='store_true',
                   help='Cross-check nested-AD truth vs FD of the Jacobian '
                        'for the first cosmology')
    return p


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"devices: {jax.devices()}", flush=True)

    d = np.load(args.data)
    cosmos = jnp.asarray(d['cosmo_params_samples'][:args.count])
    k_full = np.asarray(d['k_modes'])
    stride = max(1, len(k_full) // args.nk_sub)
    k_idx = np.arange(0, len(k_full), stride)[:args.nk_sub]
    k_sub = jnp.asarray(k_full[k_idx])
    print(f"{args.count} cosmologies × {len(k_idx)} k-modes "
          f"(subsampled from {len(k_full)})")

    jac_fn, hess_fn = make_truth_fns(k_sub)

    # ── truth, with per-cosmology checkpointing ──────────────────────────────
    truth_path = os.path.join(
        args.output_dir, f'hessian_truth_n{args.count}_k{len(k_idx)}.npz')
    H_true = np.zeros((args.count, len(k_idx), NP6, NP6))
    J_true = np.zeros((args.count, len(k_idx), NP6))
    n_done = 0
    if os.path.exists(truth_path):
        prev = np.load(truth_path)
        n_done = int(prev['n_done'])
        H_true[:n_done] = prev['H_true'][:n_done]
        J_true[:n_done] = prev['J_true'][:n_done]
        print(f"resuming: {n_done}/{args.count} already done")

    for i in range(n_done, args.count):
        t0 = time.time()
        J_true[i] = np.array(jac_fn(cosmos[i]))
        H_true[i] = np.array(hess_fn(cosmos[i]))
        label = 'compile+run' if i == n_done else 'run'
        print(f"  truth {i + 1}/{args.count}  ({label} {time.time() - t0:.1f}s)",
              flush=True)
        np.savez(truth_path, H_true=H_true, J_true=J_true, n_done=i + 1,
                 cosmos=np.array(cosmos), k_idx=k_idx, k_sub=np.array(k_sub))
    print(f"truth → {truth_path}")

    show_analytic_structure(H_true, cosmos, COSMO_PARAM_NAMES)

    if args.fd_check:
        print("\nFD cross-check of nested AD (cosmology 0) ...", flush=True)
        H_fd = np.array(fd_hessian(cosmos[0], k_sub, jac_fn))
        scale = np.maximum(np.sqrt((H_true[0] ** 2).mean(axis=0)), 1e-12)
        rel = np.abs(H_fd - H_true[0]) / scale
        print(f"  |H_AD − H_FD| / entry RMS: median {np.median(rel):.2e}  "
              f"max {np.max(rel):.2e}")

    # ── emulators ────────────────────────────────────────────────────────────
    summary = {}
    for path in args.models:
        if not os.path.exists(path):
            print(f"\n[skip] {path} not found")
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n===== {name} =====")
        model = load_model(path)
        J_emu, H_emu = emulator_derivs(model, cosmos)
        mJ = report(name, J_emu[:, k_idx, :], J_true, COSMO_PARAM_NAMES)
        mH = report(name, H_emu[:, k_idx, :, :], H_true, COSMO_PARAM_NAMES)
        summary[name] = (mJ, mH)

    print("\n===== summary (median error relative to entry scale) =====")
    print(f"{'model':>24}  {'Jacobian':>10}  {'Hessian':>10}  {'H/J':>6}")
    for name, (mJ, mH) in summary.items():
        print(f"{name:>24}  {mJ:>10.2e}  {mH:>10.2e}  {mH / mJ:>6.1f}")
    print("\nReading: if the sobolev model's Hessian errors are already at the "
          "few-% level, Sobolev-2 supervision is unnecessary; if they are "
          "O(1), curvature is unconstrained by gradient training and Hessian "
          "supervision (or a factorized architecture, which fixes 11 of 21 "
          "entries analytically) would be needed for curvature-consuming "
          "applications (Laplace, evidence, Newton).")


if __name__ == '__main__':
    main()
