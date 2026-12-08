#!/usr/bin/env python3
"""
Score the loss-weighting sweep (emulator/runs/loss_weighting/*.pkl, names <config>_s<seed>.pkl)
plus value-only references on the upstream test set; one CSV row per model.

Metrics: |dP/P| median / p95 / max; per-column relative gradient error
E_i = RMS(dJ_i)/RMS(J_i); E_quad = sqrt(mean_i E_i^2) (dominated by the worst columns) and
E_geo = geometric mean of E_i (every column's factor counts the same); training seconds.

    ~/bin/crun -e discoeb python eval_weighting.py
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from evaluate_factorized import load_model, predict, compute_emulator_jacs   # noqa: E402  (all pkl formats)

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = "/cfs/data/olsa2593/EB-DISCO-EMU/emulator/training_data/upstream"
COLS = ["omega_b", "omega_cdm", "h", "n_s", "lnAs", "z"]


def train_seconds(pkl):
    real = os.path.realpath(pkl)
    key = os.path.join(os.path.basename(os.path.dirname(real)), os.path.basename(real))
    for log in glob.glob(os.path.join(ROOT, "job_outputs", "*_slurm.out")):
        with open(log, errors="ignore") as f:
            txt = f.read()
        if key in txt:
            m = re.findall(r"Total training time:\s*([\d.]+)s", txt)
            if m:
                return float(m[-1])
    return float("nan")


def score(pkl, th, P, J):
    model = load_model(pkl)
    e = np.abs(predict(model, th) / P - 1)
    Jp = compute_emulator_jacs(model, th)
    E = np.sqrt(np.mean((Jp - J) ** 2, axis=(0, 1))) / np.sqrt(np.mean(J ** 2, axis=(0, 1)))
    return dict(median=np.median(e), p95=np.percentile(e, 95), max=e.max(),
                E_quad=np.sqrt(np.mean(E ** 2)), E_geo=np.exp(np.mean(np.log(E))),
                **{f"E_{c}": E[i] for i, c in enumerate(COLS)}, train_s=train_seconds(pkl))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "emulator", "runs", "loss_weighting"))
    p.add_argument("--out", default=os.path.join(HERE, "results", "weighting_10k.csv"))
    a = p.parse_args()
    d = np.load(os.path.join(DATA, "test_jac_4096_s2.npz"))
    th, P, J = d["cosmo_params_samples"], d["power_spectra"], d["dlogPk_dtheta"]
    items = [(re.match(r"(.+)_s(\d+)\.pkl", os.path.basename(f)), f)
             for f in sorted(glob.glob(os.path.join(a.runs, "*.pkl")))]
    items = [(m.group(1), int(m.group(2)), f) for m, f in items if m]
    fixed = os.path.join(ROOT, "emulator", "runs", "upstream_study_fixed")
    for n in (10000, 100000):
        for s in (5, 6):
            items.append((f"vanilla{n // 1000}k", s, os.path.join(fixed, f"vanilla_n{n}_s{s}.pkl")))
    items = [(("vanilla10k", s, f) if c == "vanilla" else (c, s, f)) for c, s, f in items]
    rows = []
    for cfg, seed, f in items:
        r = dict(config=cfg, seed=seed, **score(f, th, P, J))
        rows.append(r)
        print(f"{cfg:16s} s{seed}  median {r['median']:.2e} max {r['max']:.2e} | E_quad {r['E_quad']:.2e} "
              f"E_geo {r['E_geo']:.2e} | " + " ".join(f"{r['E_' + c]:.1e}" for c in COLS)
              + f" | train {r['train_s']:.0f} s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nPer config (geometric mean over seeds; spread = max/min over seeds):")
    print(f"{'config':16s} {'n':>2s} {'median':>9s} {'spread':>6s} {'max':>9s} {'E_quad':>9s} {'E_geo':>9s} "
          + " ".join(f"{c:>9s}" for c in COLS) + f" {'train s':>8s}")
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]
        g = lambda k: np.exp(np.mean([np.log(r[k]) for r in rs]))
        sp = max(r["median"] for r in rs) / min(r["median"] for r in rs)
        print(f"{cfg:16s} {len(rs):2d} {g('median'):9.2e} {sp:6.2f} {g('max'):9.2e} {g('E_quad'):9.2e} "
              f"{g('E_geo'):9.2e} " + " ".join(f"{g('E_' + c):9.1e}" for c in COLS)
              + f" {np.nanmean([r['train_s'] for r in rs]):8.0f}")


if __name__ == "__main__":
    main()
