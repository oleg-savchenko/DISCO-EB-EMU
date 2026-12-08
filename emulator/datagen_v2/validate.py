#!/usr/bin/env python3
"""
Accuracy validation of the datagen_v2 outputs against
  * the stored production test set (generated on Snellius), and
  * the production pipeline re-run on the same GPU (results/prod_sol_<N>.npz),
reporting percentiles of |dP/P| and of |dJ| / RMS(column), so that the new generators'
deviations can be compared with the solver's own run-to-run noise floor.

    python validate.py results/v2_spec_512.npz results/v2_pj_512.npz
"""
import sys
import numpy as np

import os
HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "..", "training_data", "training_data_disco_eb_custom_k.npz")
NAMES = ["omega_b", "omega_cdm", "h", "n_s", "lnAs", "z"]


def pct(x):
    x = np.abs(x).ravel()
    return (f"median {np.median(x):.1e}  p99 {np.percentile(x, 99):.1e}  "
            f"p99.9 {np.percentile(x, 99.9):.1e}  max {x.max():.1e}  "
            f">1e-4: {np.mean(x > 1e-4):.3%}")


def main(paths):
    st = np.load(TEST)
    outs = {p: np.load(p) for p in paths}
    n = min(int(o["n_done"]) for o in outs.values())
    P_st, J_st = st["power_spectra"][:n], st["dlogPk_dtheta"][:n]
    ref = os.path.join(HERE, "results", f"prod_sol_{n}.npz")
    P_sol = np.load(ref)["power_spectra"][:n] if os.path.exists(ref) else None
    print(f"{n} cosmologies x {P_st.shape[1]} k\n")
    if P_sol is not None:
        print(f"{'production rerun on Sol vs stored':42s}", pct(P_sol / P_st - 1))
    for p, o in outs.items():
        assert np.allclose(o["cosmo_params_samples"][:n], st["cosmo_params_samples"][:n])
        P = o["power_spectra"][:n]
        tag = os.path.basename(p)
        print(f"{tag + ' vs stored':42s}", pct(P / P_st - 1))
        if P_sol is not None:
            print(f"{tag + ' vs production rerun':42s}", pct(P / P_sol - 1))
        if "dlogPk_dtheta" in o:
            J = o["dlogPk_dtheta"][:n]
            scale = np.sqrt(np.mean(J_st ** 2, axis=(0, 1)))
            print(f"  Jacobian columns vs stored (|dJ| / RMS column):")
            for i, nm in enumerate(NAMES):
                print(f"    {nm:10s}", pct((J[..., i] - J_st[..., i]) / scale[i]))
        ps = o["pool_seconds"]
        print(f"  speed: {len(ps)} pools, {ps.sum():.1f} s steady -> {n / ps.sum():.3f} cosmo/s; "
              f"compile {float(o['compile_seconds']):.0f} s\n")
    if len(outs) == 2:
        a, b = [o["power_spectra"][:n] for o in outs.values()]
        print(f"{'spectra file vs P(k) from P+J file':42s}", pct(a / b - 1))


if __name__ == "__main__":
    main(sys.argv[1:])
