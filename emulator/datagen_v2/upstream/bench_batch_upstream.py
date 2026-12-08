#!/usr/bin/env python3
"""
Batch-size sweep of the production generator path (gen_upstream.make_fns: matched fp64, own z
per cosmology, exact z column) for one (mode, B). Run one process per point so each gets a
clean GPU memory peak; gpu_job_batch_sweep.sh loops over the grid. Appends a row to the CSV:

    mode, B, compile_s, steady_s (median of 3 calls on different batches), cosmo_per_s,
    peak_gb, status

    python bench_batch_upstream.py --mode spec --batch 256 --csv results/batch_sweep.csv
"""
import argparse
import csv
import os
import time

import numpy as np
import jax

import bench_upstream as BU
import gen_upstream as G
from scipy.stats import qmc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["spec", "jac"], required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--csv", required=True)
    a = p.parse_args()
    B = a.batch
    BU.set_truncation(11, G.NQ)
    M = BU.model("matched")
    theta = qmc.scale(qmc.LatinHypercube(d=6, seed=7).random(4 * B), G.BOUNDS[:, 0], G.BOUNDS[:, 1])
    f_spec, f_jac = G.make_fns(M, B)
    f = f_jac if a.mode == "jac" else f_spec
    row = dict(mode=a.mode, B=B, compile_s="", steady_s="", cosmo_per_s="", peak_gb="", status="ok")
    try:
        times = []
        for i in range(4):
            args = G.batch_inputs(theta[i * B:(i + 1) * B], B, B)
            t0 = time.time()
            jax.block_until_ready(f(*args))
            times.append(time.time() - t0)
            print(f"[{a.mode} B={B}] call {i}: {times[-1]:.2f} s", flush=True)
        steady = float(np.median(times[1:]))
        row.update(compile_s=f"{times[0] - steady:.1f}", steady_s=f"{steady:.4f}",
                   cosmo_per_s=f"{B / steady:.2f}")
    except Exception as e:          # out of memory or a launch failure: record and move on
        row["status"] = type(e).__name__ + ": " + str(e).splitlines()[0][:120]
        print(row["status"], flush=True)
    try:
        row["peak_gb"] = f"{jax.devices()[0].memory_stats()['peak_bytes_in_use'] / 1e9:.2f}"
    except Exception:
        pass
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


if __name__ == "__main__":
    main()
