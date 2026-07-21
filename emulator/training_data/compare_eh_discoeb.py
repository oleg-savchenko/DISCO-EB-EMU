#!/usr/bin/env python3
"""
compare_eh_discoeb.py — How well does a DISCO-EB-*matched* Eisenstein-Hu (EH)
reference reproduce the DISCO-EB linear P(k) and its parameter Jacobians?

This quantifies the ceiling of an "emulate the correction to EH" scheme: the
smaller EH's error (in value AND in gradient), the less the network has to
learn on top of it. See text_files/analytic_factorization.md.

Matched reference (A_s / n_s handled analytically, EXACTLY as DISCO-EB does —
so those Jacobian columns are exact by construction; only the shape+growth
come from EH):

  log10 P_ref(k_h; θ) = C1                                   # global const (fit)
      + (lnAs/ln10 - 10)                                     # A_s   (exact)
      + (n_s - 1) * log10(k_phys / k_p)                      # n_s tilt (exact), k_phys = h*k_h
      + log10(k_h) + 4*log10(h)                              # k^{n_s} shape + DISCO-EB h^3 units & k_phys powers
      + 2*log10 T_EH(k_h; ω_b, ω_cdm, h)                     # jax_cosmo transfer (h/Mpc)
      + 2*log10 D_growth(a=1/(1+z); θ)                       # jax_cosmo growth

The +4 log10 h reproduces DISCO-EB's h-dependent amplitude (utils multiplies
P by h^3, and the physical-k powers k_phys^1 add one more) so the reference's
h-column is faithful; the residual per-cosmology amplitude offset (mainly the
growth-normalisation convention) is reported separately — it is a smooth
function of θ that an EH-ratio emulator would absorb trivially.

Only the EH *transfer* and *growth* routines are used (NOT jax_cosmo's
sigma8-normalised linear_matter_power, whose n_s-in-normalisation would break
the exact A_s/n_s cancellation). C1 is a single θ-independent scalar fit to
centre the log-residual; it affects no Jacobian.

Reference: training_data_10k.npz (has power_spectra AND dlogPk_dtheta).
Outputs -> emulator/training_data/EH-DISCO-EB_comparison/.
Run on GPU for speed.
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import jax_cosmo
import jax_cosmo.transfer as tklib
import jax_cosmo.background as bkgrd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import (COSMO_PARAM_NAMES, compute_deriv_metrics,
                   plot_pk_rms, plot_jac_rms, plot_jac_summary,
                   plot_deriv_comparison)
from evaluate_sobolev import compute_metrics, plot_statistics, plot_r2_comparison

K_P = 0.05
LN10 = float(np.log(10.0))
COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#00BCD4']


# ── Matched EH reference (log10 P, without the global constant C1) ────────────

def eh_log10_pk_raw(cosmo6, k_h, include_growth=True):
    """include_growth=True (default) matches the original EH-DISCO-EB_comparison
    analysis (transfer + growth). include_growth=False drops the growth term:
    jax_cosmo's growth is scale-INDEPENDENT, so it gives EXACTLY ZERO shape/
    k-structure benefit (measured shape-capture for z is ~0%) — its only effect
    is explaining ~99% of z's FULL (mostly-amplitude) Jacobian analytically,
    which starves the learned residual's z-signal to ~1% of its original scale.
    For a network trained with a value-only loss (no Sobolev term), that
    residual is at or below the network's inherent gradient-fitting noise
    floor, so the z-Jacobian gets WORSE despite z's P(k) value role being
    handled fine. include_growth=False avoids this: z's response reverts to
    being fully learned by the network (as in the 'primordial' reference),
    while the transfer-function benefit for omega_b/omega_cdm/h — which IS
    where the real shape capture and the resulting Jacobian improvement comes
    from — is retained unchanged. See text_files/eh_reference_comparison.md.
    """
    ob_h2, omc_h2, h, ns, lnAs, z = cosmo6
    cosmo = jax_cosmo.Cosmology(
        Omega_b=ob_h2 / h**2,
        Omega_c=omc_h2 / h**2,
        h=h,
        n_s=0.96,      # dummy: unused by Eisenstein_Hu / growth_factor
        sigma8=0.8,    # dummy: unused
        Omega_k=0.0, w0=-0.99, wa=0.0)
    a = 1.0 / (1.0 + z)
    T = tklib.Eisenstein_Hu(cosmo, k_h)                    # k in h/Mpc
    if include_growth:
        g = bkgrd.growth_factor(cosmo, jnp.atleast_1d(a))[0]
        growth_term = 2.0 * jnp.log10(g)
    else:
        growth_term = 0.0
    k_phys = h * k_h                                        # 1/Mpc (DISCO-EB units)
    return ((lnAs / LN10 - 10.0)
            + (ns - 1.0) * jnp.log10(k_phys / K_P)
            + jnp.log10(k_h) + 4.0 * jnp.log10(h)
            + 2.0 * jnp.log10(T)
            + growth_term)


def build_parser():
    p = argparse.ArgumentParser(
        description="Compare a matched EH reference to DISCO-EB P(k) & Jacobians.")
    p.add_argument('--data',
                   default='./emulator/training_data/training_data_10k.npz')
    p.add_argument('--n-eval', type=int, default=0,
                   help='Use first N cosmologies (0 = all)')
    p.add_argument('--n-show', type=int, default=200,
                   help='Curves to overplot in the Jacobian panels')
    p.add_argument('--output-dir',
                   default='./emulator/training_data/EH-DISCO-EB_comparison')
    return p


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"devices: {jax.devices()}")

    d = np.load(args.data)
    params  = jnp.asarray(d['cosmo_params_samples'], dtype=jnp.float64)
    k_h     = jnp.asarray(d['k_modes'], dtype=jnp.float64)          # h/Mpc
    P_true  = np.asarray(d['power_spectra'], dtype=np.float64)      # (N, Nk)
    J_true  = np.asarray(d['dlogPk_dtheta'], dtype=np.float64)      # (N, Nk, 6)
    if args.n_eval:
        params, P_true, J_true = params[:args.n_eval], P_true[:args.n_eval], J_true[:args.n_eval]
    N, Nk = P_true.shape
    pnames = (list(d['cosmo_params_names']) if 'cosmo_params_names' in d.files
              else COSMO_PARAM_NAMES)
    print(f"{N} cosmologies x {Nk} k-modes; k in "
          f"[{float(k_h.min()):.1e}, {float(k_h.max()):.1e}] h/Mpc", flush=True)

    # ── EH reference log10 P and analytic Jacobian ───────────────────────────
    logP_ref_raw = jax.jit(jax.vmap(eh_log10_pk_raw, in_axes=(0, None)))(params, k_h)
    logP_ref_raw = np.asarray(logP_ref_raw)
    logP_true = np.log10(P_true + 1e-30)

    # single global constant: centre the log residual (θ-independent; no J effect)
    C1 = float(np.mean(logP_true - logP_ref_raw))
    logP_ref = logP_ref_raw + C1
    print(f"fitted global log10 offset C1 = {C1:.4f}")

    J_eh = jax.jit(jax.vmap(jax.jacfwd(eh_log10_pk_raw), in_axes=(0, None)))(params, k_h)
    J_eh = np.asarray(J_eh)                                          # (N, Nk, 6)

    # ── P(k) error: global-offset vs shape (per-cosmology amplitude removed) ─
    frac = 10.0 ** (logP_ref - logP_true) - 1.0                     # global C1
    pk_rms    = float(np.sqrt(np.mean(frac ** 2)))
    pk_median = float(np.median(np.abs(frac)))
    pk_p95    = float(np.percentile(np.abs(frac), 95))

    # per-cosmology amplitude offset (k-independent): what an EH-ratio emulator
    # would absorb as a smooth function of θ. Removing it isolates the k-SHAPE.
    offset = np.mean(logP_true - logP_ref, axis=1, keepdims=True)   # (N,1)
    frac_shape = 10.0 ** (logP_ref + offset - logP_true) - 1.0
    sh_rms    = float(np.sqrt(np.mean(frac_shape ** 2)))
    sh_median = float(np.median(np.abs(frac_shape)))
    sh_p95    = float(np.percentile(np.abs(frac_shape), 95))
    print(f"\nP(k) fractional error, EH vs DISCO-EB:")
    print(f"  global offset : RMS={pk_rms:.2%}  median|.|={pk_median:.2%}  p95={pk_p95:.2%}")
    print(f"  shape only    : RMS={sh_rms:.2%}  median|.|={sh_median:.2%}  p95={sh_p95:.2%}"
          f"   (per-cosmology amplitude marginalised — the residual to learn)")

    # ── Jacobian error, per column ───────────────────────────────────────────
    # 'full'  : total gradient capture.
    # 'shape' : after removing the per-(cosmology, column) k-mean from BOTH
    #           J_true and J_eh. The k-mean is d/dθ of the k-averaged log P,
    #           i.e. the derivative of the amplitude offset — a smooth scalar
    #           function of θ that an EH-ratio emulator learns trivially. The
    #           k-STRUCTURE that remains is the hard part; shape-capture is the
    #           fair measure of how much of it EH provides.
    ref_rms = np.sqrt(np.mean(J_true ** 2, axis=(0, 1))) + 1e-30    # (6,)
    dJ_rms  = np.sqrt(np.mean((J_eh - J_true) ** 2, axis=(0, 1)))
    rel_rms = dJ_rms / ref_rms
    capture = 1.0 - rel_rms

    Jt_s = J_true - J_true.mean(axis=1, keepdims=True)              # k-mean removed
    Je_s = J_eh   - J_eh.mean(axis=1, keepdims=True)
    ref_rms_s = np.sqrt(np.mean(Jt_s ** 2, axis=(0, 1))) + 1e-30
    rel_rms_s = np.sqrt(np.mean((Je_s - Jt_s) ** 2, axis=(0, 1))) / ref_rms_s
    capture_s = 1.0 - rel_rms_s

    print("\nJacobian (analytic EH vs DISCO-EB), per column:")
    print(f"{'param':>14} {'RMS(J_true)':>12} {'capture(full)':>14} {'capture(shape)':>15}")
    for i, pn in enumerate(pnames):
        print(f"{pn:>14} {ref_rms[i]:>12.3e} {capture[i]:>13.1%} {capture_s[i]:>14.1%}")

    # ── CSV ──────────────────────────────────────────────────────────────────
    with open(os.path.join(args.output_dir, 'eh_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['quantity', 'value'])
        w.writerow(['pk_rms_frac', pk_rms]); w.writerow(['pk_median_abs_frac', pk_median])
        w.writerow(['pk_p95_abs_frac', pk_p95]); w.writerow(['C1', C1])
        w.writerow(['pk_shape_rms_frac', sh_rms])
        w.writerow(['pk_shape_median_abs_frac', sh_median])
        w.writerow(['pk_shape_p95_abs_frac', sh_p95])
        for i, pn in enumerate(pnames):
            w.writerow([f'jac_capture_full_{pn}', capture[i]])
            w.writerow([f'jac_capture_shape_{pn}', capture_s[i]])

    rng = np.random.default_rng(0)
    idx = rng.choice(N, size=min(args.n_show, N), replace=False)

    # ── Plot 1: P(k) fractional-error bands vs k — global & shape ────────────
    fig, axg = plt.subplots(1, 2, figsize=(15, 5), sharey=False)
    kk = np.asarray(k_h)
    for ax, fr, ttl, rms, md in [
        (axg[0], frac, 'as-is reference (global amplitude)', pk_rms, pk_median),
        (axg[1], frac_shape, 'shape only (per-cosmology amplitude removed)', sh_rms, sh_median)]:
        for lo, hi, a_ in [(16, 84, 0.30), (2.5, 97.5, 0.18)]:
            ax.fill_between(kk, np.percentile(fr, lo, axis=0),
                            np.percentile(fr, hi, axis=0), color='#2196F3', alpha=a_,
                            label=f'{lo:g}-{hi:g} pctl')
        ax.plot(kk, np.median(fr, axis=0), color='#0D47A1', lw=1.5, label='median')
        ax.axhline(0, color='k', lw=0.6, ls='--')
        ax.set_xscale('log')
        ax.set_xlabel(r'$k$ [h/Mpc]')
        ax.set_ylabel(r'$(P_{\rm EH}-P_{\rm DISCO})/P_{\rm DISCO}$')
        ax.set_title(f'{ttl}\nRMS={rms:.2%}, median|.|={md:.2%}', fontsize=10)
        ax.grid(True, which='both', ls='--', lw=0.4, alpha=0.5); ax.legend(fontsize=8)
    fig.suptitle('Matched EH vs DISCO-EB: fractional P(k) error', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.output_dir, 'eh_pk_frac_error.png'), dpi=150)

    # ── Plot 1b: the per-cosmology amplitude offset vs h and z (learnable) ───
    pn_list = list(pnames)
    hcol = np.asarray(params[:, 2]); zcol = np.asarray(params[:, pn_list.index('z')]) \
        if 'z' in pn_list else np.asarray(params[:, 5])
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(12, 4.5))
    b1.scatter(hcol, offset[:, 0], s=6, alpha=0.3, color='#4CAF50')
    b1.set_xlabel('h'); b1.set_ylabel('per-cosmology log10 amplitude offset (rel. C1)')
    b1.set_title('Residual amplitude vs h'); b1.grid(True, ls='--', lw=0.4, alpha=0.5)
    b2.scatter(zcol, offset[:, 0], s=6, alpha=0.3, color='#FF9800')
    b2.set_xlabel('z'); b2.set_title('Residual amplitude vs z (growth-norm convention)')
    b2.grid(True, ls='--', lw=0.4, alpha=0.5)
    fig.suptitle('Per-cosmology amplitude offset an EH-ratio emulator would absorb '
                 '(smooth in θ)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.output_dir, 'eh_amplitude_offset.png'), dpi=150)

    # ── Plot 2: Jacobian curves per parameter (true gray, EH coloured) ───────
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for i, pn in enumerate(pnames):
        ax = axes.flat[i]
        ax.plot(np.asarray(k_h), J_true[idx, :, i].T, color='0.6', lw=0.4, alpha=0.25)
        ax.plot(np.asarray(k_h), J_eh[idx, :, i].T, color=COLORS[i], lw=0.4, alpha=0.25)
        ax.plot([], [], color='0.5', lw=1.5, label='DISCO-EB')
        ax.plot([], [], color=COLORS[i], lw=1.5, label='matched EH')
        ax.set_xscale('log')
        ax.set_title(f'$\\partial\\log_{{10}}P/\\partial({pn})$   '
                     f'(capture {capture[i]:.0%})', fontsize=10)
        ax.set_xlabel(r'$k$ [h/Mpc]')
        ax.grid(True, which='both', ls='--', lw=0.3, alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle('Parameter Jacobians: DISCO-EB vs matched-EH (analytic). '
                 'lnAs & n_s are exact by construction.', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(args.output_dir, 'eh_jac_curves.png'), dpi=150)

    # ── Plot 3: per-column capture — full vs shape (k-mean removed) ──────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(pnames)); w = 0.4
    a1.bar(x - w/2, np.clip(capture, -0.1, 1.0), w, color='#90CAF9', label='full gradient')
    a1.bar(x + w/2, np.clip(capture_s, -0.1, 1.0), w, color='#1565C0',
           label='shape only (k-mean removed)')
    a1.axhline(1.0, color='k', lw=0.6, ls='--')
    a1.set_xticks(x); a1.set_xticklabels([f'${p}$' for p in pnames], rotation=30, ha='right')
    a1.set_ylabel('gradient capture  (1 - rel-RMS)')
    a1.set_title('Jacobian capture per column')
    a1.legend(fontsize=8); a1.grid(True, axis='y', ls='--', lw=0.4, alpha=0.5)
    a2.bar(x - w/2, np.clip(rel_rms, 1e-17, None), w, color='#90CAF9', label='full')
    a2.bar(x + w/2, np.clip(rel_rms_s, 1e-17, None), w, color='#1565C0', label='shape')
    a2.set_yscale('log')
    a2.set_xticks(x); a2.set_xticklabels([f'${p}$' for p in pnames], rotation=30, ha='right')
    a2.set_ylabel('relative-RMS Jacobian error'); a2.set_title('Residual the emulator would learn')
    a2.legend(fontsize=8); a2.grid(True, axis='y', which='both', ls='--', lw=0.4, alpha=0.5)
    fig.suptitle('What EH provides (higher=better) and the residual left to learn. '
                 'shape = k-structure only (amplitude offset, learned trivially, removed)',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(args.output_dir, 'eh_jac_capture.png'), dpi=150)

    # ── evaluate_sobolev-style per-k plots, in TWO consistent variants ───────
    # Both P(k) and Jacobian treat the per-cosmology amplitude offset the SAME
    # way within a variant (the earlier single set mixed them):
    #   raw/   : offset PRESENT in both — EH reference "as-is" (global C1 for
    #            P(k); analytic J_eh). P(k) shows the per-cosmology amplitude
    #            scatter; Jacobian columns show the k-flat ∂offset/∂θ shift.
    #   shape/ : offset REMOVED in both — the residual an EH-ratio emulator
    #            actually has to learn (per-cosmology amplitude matched for
    #            P(k); k-mean removed from J_true & J_eh). BAO-localised.
    lbl = ['matched EH']
    kk = np.asarray(k_h)

    def make_eval_plots(sub, P_pred, Jt, Je):
        od = os.path.join(args.output_dir, sub)
        os.makedirs(od, exist_ok=True)
        met = [compute_metrics(P_true, P_pred)]
        dm  = [compute_deriv_metrics(Jt, Je, pnames)]
        plot_statistics(kk, met, lbl, output=os.path.join(od, 'eh_statistics.png'))
        plot_r2_comparison(met, lbl, output=os.path.join(od, 'eh_r2_summary.png'))
        plot_pk_rms(kk, np.log10(P_true + 1e-30), [np.log10(P_pred + 1e-30)], lbl,
                    output=os.path.join(od, 'eh_rms_pk.png'))
        plot_deriv_comparison(kk, Jt, [Je], lbl, pnames,
                              output=os.path.join(od, 'eh_deriv_comparison.png'))
        plot_jac_rms(kk, Jt, [Je], lbl, pnames,
                     output=os.path.join(od, 'eh_rms_jac.png'))
        plot_jac_summary(dm, lbl, pnames, output=os.path.join(od, 'eh_jac_summary.png'))

    # raw: offset present everywhere (global-C1 P(k), analytic J_eh)
    make_eval_plots('raw', 10.0 ** logP_ref, J_true, J_eh)
    # shape: offset removed everywhere (per-cosmology matched P(k), k-mean-removed J)
    make_eval_plots('shape', 10.0 ** (logP_ref + offset), Jt_s, Je_s)

    print(f"\nPlots + CSV -> {args.output_dir}  (raw/ and shape/ variants)", flush=True)


if __name__ == '__main__':
    main()
