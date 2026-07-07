#!/usr/bin/env python3
"""
emulator/EH/generate_eh_data.py — Generate EH training data with Jacobians.

Produces an .npz in the same format as emulator/training_data/generate_training_data.py,
extended with dlogPk_dtheta (∂log₁₀P(k)/∂θᵢ) for Sobolev training experiments.

Uses jax_cosmo's Eisenstein-Hu transfer function (eisenhu_osc with BAO wiggles).
Jacobians are computed via jax.jacfwd (forward-mode AD) — 6 tangent passes per
cosmology, far cheaper than 420 reverse passes through the adjoint.

Parameter space: [omega_b, omega_cdm, h, n_s, sigma8, z]
sigma8 is used directly as the amplitude parameter (no conversion from A_s).
"""

import argparse
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import jax
import jax.numpy as jnp
import jax_cosmo
import jax_cosmo.power as jcp

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import generate_lhs_samples, plot_power_spectra, plot_lhs_samples

EH_PARAM_NAMES = ['omega_b', 'omega_cdm', 'h', 'n_s', 'sigma8', 'z']

EH_BOUNDS = np.array([
    [0.01865, 0.02625],  # omega_b
    [0.05,    0.255  ],  # omega_cdm
    [0.64,    0.82   ],  # h
    [0.84,    1.1    ],  # n_s
    [0.6,     1.0    ],  # sigma8
    [0.0,     5.0    ],  # z
])


# ── Core JAX functions ────────────────────────────────────────────────────────

def _log_pk_impl(cosmo_params, k_modes):
    """Single cosmology → log10(P(k)), shape (N_k,)."""
    ob_h2, omc_h2, h, ns, s8, z = cosmo_params
    cosmo = jax_cosmo.Cosmology(
        Omega_b=ob_h2 / h**2,
        Omega_c=omc_h2 / h**2,
        h=h,
        n_s=ns,
        sigma8=s8,
        Omega_k=0.,
        w0=-1.,
        wa=0.,
    )
    pk = jcp.linear_matter_power(cosmo, k_modes, a=1.0 / (1.0 + z))
    return jnp.log10(pk + 1e-30)


# Batched log10(P(k)): (N, N_k)
_batched_log_pk = jax.jit(jax.vmap(_log_pk_impl, in_axes=(0, None)))

# Jacobian per sample via forward-mode AD: (N_k, 6)
_jac_single = jax.jacfwd(_log_pk_impl, argnums=0)

# Batched Jacobian: (N, N_k, 6)
_batched_jac = jax.jit(jax.vmap(_jac_single, in_axes=(0, None)))


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_derivatives(k_modes, dlogPk_dtheta, n_show=100, output=None):
    """
    2×3 subplot grid: one panel per parameter, showing n_show derivative curves
    plus the median in bold.

    dlogPk_dtheta: (N, N_k, 6)
    """
    n_params = len(EH_PARAM_NAMES)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    axes = axes.flatten()

    idx = np.random.default_rng(0).choice(dlogPk_dtheta.shape[0],
                                          size=min(n_show, dlogPk_dtheta.shape[0]),
                                          replace=False)
    subset = dlogPk_dtheta[idx]  # (n_show, N_k, 6)

    for i, (ax, name) in enumerate(zip(axes, EH_PARAM_NAMES)):
        curves = subset[:, :, i]        # (n_show, N_k)
        median = np.median(dlogPk_dtheta[:, :, i], axis=0)

        for c in curves:
            ax.semilogx(k_modes, c, color='steelblue', alpha=0.15, lw=0.7)
        ax.semilogx(k_modes, median, color='black', lw=2.0, label='median')

        ax.set_xlabel('k [h/Mpc]', fontsize=9)
        ax.set_ylabel(f'∂log₁₀P/∂{name}', fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
        ax.legend(fontsize=8)

    fig.suptitle('∂log₁₀P(k)/∂θ  —  100 random cosmologies  (EH)', fontsize=12)
    if output:
        fig.savefig(output, dpi=150, bbox_inches='tight')
        print(f"Derivatives plot → {output}")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Generate EH training data with Jacobians via LHS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--num-samples', type=int,   default=10_000)
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--batch-size',  type=int,   default=500)
    p.add_argument('--output', default='./emulator/EH/training_data_eh.npz')
    p.add_argument('--k-min',  type=float, default=1e-5)
    p.add_argument('--k-max',  type=float, default=10.0)
    p.add_argument('--num-k',  type=int,   default=420)
    for name, (lo, hi) in zip(
        ['ob-h2', 'omc-h2', 'h', 'ns', 'sigma8', 'z'], EH_BOUNDS
    ):
        p.add_argument(f'--{name}-min', type=float, default=float(lo))
        p.add_argument(f'--{name}-max', type=float, default=float(hi))
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = build_parser().parse_args()

    bounds = np.array([
        [args.ob_h2_min,  args.ob_h2_max ],
        [args.omc_h2_min, args.omc_h2_max],
        [args.h_min,      args.h_max     ],
        [args.ns_min,     args.ns_max    ],
        [args.sigma8_min, args.sigma8_max],
        [args.z_min,      args.z_max     ],
    ])
    k_modes = np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.num_k)
    cosmo_params_samples = generate_lhs_samples(args.num_samples, bounds, seed=args.seed)
    print(f"Generated {args.num_samples} LHS samples  |  "
          f"k: [{args.k_min:.1e}, {args.k_max:.1e}]  |  {args.num_k} modes")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size

    def _run_batch(params_batch):
        """Return (log_pk, jac) for a fixed-size batch."""
        log_pk = _batched_log_pk(params_batch, k_modes)
        jac    = _batched_jac(params_batch, k_modes)
        return log_pk, jac

    print(f"Warm-up: JIT compile (batch_size={args.batch_size})...", flush=True)
    t0 = time.time()
    lp0, j0 = _run_batch(cosmo_params_samples[:args.batch_size])
    lp0.block_until_ready(); j0.block_until_ready()
    print(f"  done in {time.time() - t0:.1f}s  [batch 1/{num_batches}]")

    log_pks = [lp0]
    jacs    = [j0]

    t_batch = time.time()
    for i in range(1, num_batches):
        start = i * args.batch_size
        end   = min(start + args.batch_size, args.num_samples)
        n_last = end - start
        print(f"Batch {i + 1}/{num_batches}  samples {start}–{end - 1}", flush=True)
        if n_last < args.batch_size:
            n_pad  = args.batch_size - n_last
            padded = np.concatenate(
                [cosmo_params_samples[start:end], cosmo_params_samples[:n_pad]], axis=0
            )
            lp, jac = _run_batch(padded)
            log_pks.append(lp[:n_last])
            jacs.append(jac[:n_last])
        else:
            lp, jac = _run_batch(cosmo_params_samples[start:end])
            log_pks.append(lp)
            jacs.append(jac)

    print(f"Finished {args.num_samples} cosmologies in {time.time() - t_batch:.1f}s")

    log_pk_all = np.array(jnp.concatenate(log_pks, axis=0))   # (N, N_k)
    jac_all    = np.array(jnp.concatenate(jacs,    axis=0))   # (N, N_k, 6)
    power_spectra = 10.0 ** log_pk_all                         # linear P(k)

    np.savez(
        args.output,
        cosmo_params_samples=cosmo_params_samples,
        cosmo_params_names=np.array(EH_PARAM_NAMES),
        k_modes=k_modes,
        power_spectra=power_spectra,
        dlogPk_dtheta=jac_all,
    )
    print(f"Saved → {args.output}")
    print(f"  cosmo_params_samples : {cosmo_params_samples.shape}")
    print(f"  power_spectra        : {power_spectra.shape}")
    print(f"  dlogPk_dtheta        : {jac_all.shape}")

    stem = os.path.splitext(args.output)[0]
    plot_lhs_samples(cosmo_params_samples, param_names=EH_PARAM_NAMES,
                     output=f"{stem}_lhs.png")
    plot_power_spectra(k_modes, power_spectra, output=f"{stem}_pks.png")
    plot_derivatives(k_modes, jac_all, n_show=100, output=f"{stem}_derivs.png")
    print(f"Plots  → {stem}_lhs.png, {stem}_pks.png, {stem}_derivs.png")


if __name__ == '__main__':
    main()
