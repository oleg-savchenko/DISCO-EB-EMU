#!/usr/bin/env python3
"""
Score PCA emulators (emulator/runs/pca/<config>_s<seed>.pkl, format pca_v1) and their non-PCA
counterparts on the upstream test set (4096 cosmologies, k in 1/Mpc).

Metrics as elsewhere: |ΔP/P| median / p95 / max, per-column E_i = RMS(ΔJ_i)/RMS(J_i), E_quad.
Non-PCA references (same data, seeds, schedule and loss):
  value-only 10k  runs/upstream_study_fixed/vanilla_n10000_s{5,6} + runs/loss_weighting/vanilla_s7
  Sobolev 10k     runs/loss_weighting/pow1_l3_s{5,6,7}   (equal relative weights, λ = 3)
and at 30k: runs/upstream_study_fixed/vanilla_n30000_s{5,6,7}, runs/upstream_study_pow1/sobolev_n30000_s{5,6,7} (λ = 1).

    ~/bin/crun -e discoeb python emulator/pca/eval_pca.py
"""
import glob
import os
import pickle
import re
import sys

import numpy as np
import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
jax.config.update("jax_enable_x64", True)
import evaluate_factorized as evf      # noqa: E402
from train import forward              # noqa: E402

TEST = "/cfs/data/olsa2593/EB-DISCO-EMU/emulator/training_data/upstream/test_jac_4096_s2.npz"
COLS = ["ω_b", "ω_cdm", "h", "n_s", "lnA_s", "z"]
R = os.path.join(ROOT, "emulator", "runs")


def pca_fns(m):
    def f(x):
        c = forward(m["weights"], m["h_params"], m["param_mean"], m["param_std"],
                    m["feat_mean"], m["feat_std"], x)
        return jnp.asarray(m["pca_mean"]) + c @ jnp.asarray(m["pca_components"])
    return jax.jit(jax.vmap(f)), jax.jit(jax.vmap(jax.jacfwd(f)))


def score(lp_pred, J_pred, P, J):
    e = np.abs(10 ** lp_pred / P - 1)
    E = np.sqrt(np.mean((J_pred - J) ** 2, axis=(0, 1))) / np.sqrt(np.mean(J ** 2, axis=(0, 1)))
    return dict(median=np.median(e), p95=np.percentile(e, 95), max=e.max(),
                E_quad=np.sqrt(np.mean(E ** 2)), **{c: E[i] for i, c in enumerate(COLS)})


def main():
    d = np.load(TEST)
    th, P, J = d["cosmo_params_samples"], d["power_spectra"], d["dlogPk_dtheta"]
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "pca", "*.pkl"))):
        m = pickle.load(open(f, "rb"))
        cfg = re.sub(r"_s\d+\.pkl$", "", os.path.basename(f))
        fp, fj = pca_fns(m)
        r = score(np.asarray(fp(jnp.asarray(th))), np.asarray(fj(jnp.asarray(th))), P, J)
        rows.append(dict(config=cfg, train_s=m.get("train_seconds", np.nan), **r))
    refs = {"noPCA_value_10k": [f"{R}/upstream_study_fixed/vanilla_n10000_s5.pkl",
                                f"{R}/upstream_study_fixed/vanilla_n10000_s6.pkl",
                                f"{R}/loss_weighting/vanilla_s7.pkl"],
            "noPCA_sobolev_10k": [f"{R}/loss_weighting/pow1_l3_s{s}.pkl" for s in (5, 6, 7)],
            "noPCA_value_30k": [f"{R}/upstream_study_fixed/vanilla_n30000_s{s}.pkl" for s in (5, 6, 7)],
            "noPCA_sobolev_30k_l1": [f"{R}/upstream_study_pow1/sobolev_n30000_s{s}.pkl" for s in (5, 6, 7)]}
    for cfg, files in refs.items():
        for f in files:
            if not os.path.exists(f):
                continue
            m = evf.load_model(f)
            lp = np.log10(evf.predict(m, th))
            rows.append(dict(config=cfg, train_s=np.nan, **score(lp, evf.compute_emulator_jacs(m, th), P, J)))

    keys = ["median", "p95", "max", "E_quad"] + COLS
    print(f"{'config':26s} {'n':>2s} " + " ".join(f"{k:>8s}" for k in keys) + f" {'train s':>8s}")
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]
        g = lambda k: np.exp(np.mean([np.log(r[k]) for r in rs]))
        print(f"{cfg:26s} {len(rs):2d} " + " ".join(f"{g(k):8.1e}" for k in keys)
              + f" {np.nanmean([r['train_s'] for r in rs]):8.0f}")


if __name__ == "__main__":
    main()
