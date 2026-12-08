#!/usr/bin/env python3
"""
CLASS reference P(k, z) for the first N test-set cosmologies on our k grid [h/Mpc], same
cosmology convention as emulator/utils.py (CPL fluid w0=-0.99, wa=0, cs2=0.99, one massive
nu 0.06 eV, N_ur=2.046, T_cmb=2.72548, Y_He=0.248, k_pivot=0.05, no reionization).
Total-matter P(k) (CDM + baryons + massive nu). Runs on CPU in the jaxemu env:

    ~/bin/crun -e jaxemu python class_ref.py --n 8 [--precise]
"""
import argparse
import os
import time
import numpy as np
from classy import Class

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "..", "..", "training_data", "training_data_disco_eb_custom_k.npz")


def class_pk(th, k_h, precise, recfast=False):
    ob, oc, h, ns, lnAs, z = th
    p = {
        "output": "mPk", "P_k_max_h/Mpc": float(k_h.max() * 1.05), "z_pk": float(z),
        "h": h, "omega_b": ob, "omega_cdm": oc, "A_s": np.exp(lnAs) * 1e-10, "n_s": ns,
        "k_pivot": 0.05, "T_cmb": 2.72548, "YHe": 0.248, "N_ur": 2.046, "N_ncdm": 1,
        "m_ncdm": 0.06, "Omega_Lambda": 0.0, "w0_fld": -0.99, "wa_fld": 0.0,
        "cs2_fld": 0.99, "use_ppf": "no", "reio_parametrization": "reio_none",
    }
    if precise:  # tighter perturbation/transfer settings, no fluid/RSA approximations
        p.update({"tol_perturbations_integration": 1e-7, "radiation_streaming_approximation": 3,
                  "ur_fluid_approximation": 3, "ncdm_fluid_approximation": 3,
                  "tight_coupling_trigger_tau_c_over_tau_h": 0.005,
                  "tight_coupling_trigger_tau_c_over_tau_k": 0.005,
                  "l_max_g": 30, "l_max_pol_g": 30, "l_max_ur": 30, "l_max_ncdm": 30,
                  "k_per_decade_for_pk": 50, "k_per_decade_for_bao": 200})
    if recfast:  # CLASS v3 defaults to HyRec; our fork and upstream DISCO-EB use Recfast
        p["recombination"] = "RECFAST"
    c = Class()
    c.set(p)
    c.compute()
    Pk = np.array([c.pk(k * h, z) for k in k_h]) * h**3   # (Mpc/h)^3
    c.struct_cleanup()
    c.empty()
    return Pk


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--precise", action="store_true")
    ap.add_argument("--recfast", action="store_true")
    a = ap.parse_args()
    d = np.load(TEST)
    th, k_h = d["cosmo_params_samples"][:a.n], d["k_modes"]
    t0 = time.time()
    P = np.stack([class_pk(t, k_h, a.precise, a.recfast) for t in th])
    tag = ("precise" if a.precise else "default") + ("_recfast" if a.recfast else "")
    np.savez(os.path.join(HERE, "results", f"class_{tag}_{a.n}.npz"), power_spectra=P,
             cosmo_params_samples=th, k_modes=k_h)
    print(f"CLASS ({tag}) for {a.n} cosmologies in {time.time() - t0:.1f} s")
