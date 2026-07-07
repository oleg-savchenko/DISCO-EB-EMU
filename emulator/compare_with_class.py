"""Compare a single DISCO-EB power spectrum against CLASS."""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import compute_matter_power


def get_class_pk(ob_h2, omc_h2, h, ns, lnAs, z, k_h):
    from classy import Class
    Tnu = (4.0 / 11.0) ** (1.0 / 3.0)
    N_nu_rel = 3.046 - 1.0 * (Tnu / ((4.0 / 11.0) ** (1.0 / 3.0))) ** 4
    cosmo = Class()
    cosmo.set({
        'h': h, 'omega_b': ob_h2, 'omega_cdm': omc_h2,
        'ln10^{10}A_s': lnAs, 'n_s': ns,
        'T_cmb': 2.72548, 'YHe': 0.248,
        'N_ur': N_nu_rel, 'N_ncdm': 1.0, 'm_ncdm': 0.06, 'T_ncdm': Tnu,
        'Omega_k': 0.0, 'Omega_Lambda': 0.0, 'w0_fld': -0.99, 'wa_fld': 0.0,
        'cs2_fld': 1.0, 'use_ppf': 'no',
        'gauge': 'synchronous', 'reio_parametrization': 'reio_none',
        'recombination': 'RECFAST', 'output': 'mPk',
        'P_k_max_1/Mpc': float(np.max(k_h)) * h * 1.01,
        'z_max_pk': max(float(z), 1e-3),
        'l_max_g': 31, 'l_max_pol_g': 31, 'l_max_ur': 31, 'l_max_ncdm': 31,
    })
    cosmo.compute()
    Pk = h**3 * np.array([cosmo.pk_lin(float(ki) * h, float(z)) for ki in k_h])
    cosmo.struct_cleanup()
    cosmo.empty()
    return Pk


def main():
    p = argparse.ArgumentParser(description="Compare DISCO-EB P(k) with CLASS.")
    p.add_argument('--npz-file', required=True, help="Training data NPZ file.")
    p.add_argument('--sample-index', type=int, default=0)
    p.add_argument('--output', default=None, help="Output plot file (default: show).")
    args = p.parse_args()

    data = np.load(args.npz_file)
    k_modes = data['k_modes']
    cosmo_params = data['cosmo_params_samples'][args.sample_index]
    ob_h2, omc_h2, h, ns, lnAs, z = cosmo_params

    if 'power_spectra' in data.files:
        Pk_disco = data['power_spectra'][args.sample_index]
        print("Loaded DISCO-EB P(k) from NPZ.")
    else:
        print("Computing DISCO-EB P(k)...")
        Pk_disco, _ = compute_matter_power(cosmo_params, k_modes)
        Pk_disco = np.array(Pk_disco)

    print(f"Computing CLASS P(k) for sample #{args.sample_index} (z={z:.2f})...")
    Pk_class = get_class_pk(ob_h2, omc_h2, h, ns, lnAs, z, k_modes)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    ax1.loglog(k_modes, Pk_disco, label='DISCO-EB', lw=2)
    ax1.loglog(k_modes, Pk_class, label='CLASS',    lw=2, ls='--')
    ax1.set_ylabel(r'$P(k)$ [(Mpc/h)$^3$]')
    ax1.set_title(f'Sample #{args.sample_index},  z={z:.2f}')
    ax1.legend()
    ax1.grid(True, which='both', ls='--', lw=0.5)

    ratio = Pk_disco / Pk_class
    ax2.semilogx(k_modes, ratio, color='purple', lw=2)
    ax2.axhline(1.00, color='gray', ls='--', lw=1)
    ax2.axhline(1.01, color='red',  ls=':',  lw=0.8)
    ax2.axhline(0.99, color='red',  ls=':',  lw=0.8)
    ax2.set_xlabel(r'$k$ [h/Mpc]')
    ax2.set_ylabel(r'$P_\mathrm{DISCO{-}EB} / P_\mathrm{CLASS}$')
    ax2.set_ylim(0.97, 1.03)
    ax2.grid(True, which='both', ls='--', lw=0.5)

    plt.tight_layout()
    if args.output:
        plt.savefig(args.output, dpi=150, bbox_inches='tight')
        print(f"Saved plot → {args.output}")
    else:
        plt.show()


if __name__ == '__main__':
    main()
