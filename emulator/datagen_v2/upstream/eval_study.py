#!/usr/bin/env python3
"""
Vanilla-vs-Sobolev study on upstream DISCO-EB data: score every model of the sweep on the
upstream test set and tabulate error against N and against GPU time.

Metrics per model (test set: 4096 cosmologies x 420 k):
  P(k):      median / p95 / p99.9 / max of |P_pred / P_true - 1| and RMS of the log10 residual
  gradients: per column RMS(J_pred - J_true) / RMS(J_true) (the clean metric of
             rescore_clean_metric.py), and their quadrature mean over the 6 columns

GPU time = generation (steady per-cosmology cost x N + one compile) + the model's training
time, read from its job log ("Total training time").

    ~/bin/crun -e discoeb python eval_study.py --runs-dir RUNS --test TEST.npz --out CSV
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from evaluate_factorized import load_model, predict, compute_emulator_jacs   # noqa: E402  (all pkl formats)

JOBLOGS = "/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs"


def train_seconds(pkl):
    """Training time from the job log that saved this pkl."""
    # match "<run dir>/<file>" so identically named models in two run dirs are not confused
    real = os.path.realpath(pkl)   # follow symlinks to the run dir the log names
    name = os.path.join(os.path.basename(os.path.dirname(real)), os.path.basename(real))
    for log in glob.glob(os.path.join(JOBLOGS, "*_slurm.out")):
        with open(log, errors="ignore") as f:
            txt = f.read()
        if name in txt:
            m = re.findall(r"Total training time:\s*([\d.]+)s", txt)
            if m:
                return float(m[-1])
    return float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--gen-spec", required=True, help="spectra-only dataset (for its GPU cost)")
    p.add_argument("--gen-jac", required=True, help="P+J dataset (for its GPU cost)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    d = np.load(a.test, allow_pickle=True)
    th, P, J = d["cosmo_params_samples"], d["power_spectra"], d["dlogPk_dtheta"]
    names = [str(x) for x in d["cosmo_params_names"]]
    cost = {}
    for mode, path in (("vanilla", a.gen_spec), ("sobolev", a.gen_jac)):
        g = np.load(path, allow_pickle=True)
        cost[mode] = (float(np.sum(g["batch_seconds"]) / int(g["n_done"])), float(g["compile_seconds"]))
        print(f"{mode}: {cost[mode][0] * 1e3:.2f} ms per cosmology, compile {cost[mode][1]:.0f} s")

    rows = []
    for pkl in sorted(glob.glob(os.path.join(a.runs_dir, "*.pkl"))):
        m = re.match(r"(vanilla|sobolev)_n(\d+)_s(\d+)\.pkl", os.path.basename(pkl))
        if not m:
            continue
        mode, n, seed = m.group(1), int(m.group(2)), int(m.group(3))
        model = load_model(pkl)
        Pp = predict(model, th)
        e = np.abs(Pp / P - 1)
        Jp = compute_emulator_jacs(model, th)
        ecol = np.sqrt(np.mean((Jp - J) ** 2, axis=(0, 1))) / np.sqrt(np.mean(J ** 2, axis=(0, 1)))
        t_train = train_seconds(pkl)
        c, comp = cost[mode]
        row = dict(mode=mode, n_train=n, seed=seed,
                   gen_s=c * n + comp, train_s=t_train, gpu_s=c * n + comp + t_train,
                   median=np.median(e), p95=np.percentile(e, 95), p999=np.percentile(e, 99.9),
                   max=e.max(), rms_log=np.sqrt(np.mean(np.log10(Pp / P) ** 2)),
                   E_deriv=np.sqrt(np.mean(ecol ** 2)),
                   **{f"E_{nm}": ecol[i] for i, nm in enumerate(names)})
        rows.append(row)
        print(f"{mode:8s} N={n:6d} s{seed}  median {row['median']:.1e} p95 {row['p95']:.1e} "
              f"max {row['max']:.1e} | E_deriv {row['E_deriv']:.2e} "
              + " ".join(f"{nm[:5]} {ecol[i]:.1e}" for i, nm in enumerate(names))
              + f" | gen {row['gen_s']:.0f} s train {t_train:.0f} s", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
