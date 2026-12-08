#!/usr/bin/env python3
"""
Concatenate spectra-only datasets from gen_upstream.py (separate LHS seeds) into one training
set, in the order given, so `--n-train N` takes nested subsets (the first file first).

GPU-time bookkeeping: batch_seconds are concatenated (so sum/n_done stays the steady cost per
cosmology); compile_seconds is the largest single compile, as if generated in one job.

    ~/bin/crun -e discoeb python concat_spectra.py OUT.npz IN1.npz IN2.npz ...
"""
import sys
import numpy as np

out, ins = sys.argv[1], sys.argv[2:]
ds = [np.load(f, allow_pickle=True) for f in ins]
k = ds[0]["k_modes"]
for d, f in zip(ds, ins):
    if int(d["n_done"]) != len(d["cosmo_params_samples"]):
        raise SystemExit(f"{f}: incomplete ({int(d['n_done'])} done)")
    if not np.array_equal(d["k_modes"], k):
        raise SystemExit(f"{f}: different k grid")
th = np.concatenate([d["cosmo_params_samples"] for d in ds])
P = np.concatenate([d["power_spectra"] for d in ds])
np.savez(out, cosmo_params_samples=th, cosmo_params_names=ds[0]["cosmo_params_names"], k_modes=k,
         k_units=ds[0]["k_units"], power_spectra=P, n_done=len(th),
         batch_seconds=np.concatenate([d["batch_seconds"] for d in ds]),
         compile_seconds=max(float(d["compile_seconds"]) for d in ds),
         lhs_seeds=np.array([int(d["lhs_seed"]) for d in ds]), sources=np.array(ins))
print(f"{out}: {len(th)} cosmologies from {len(ins)} files; "
      f"{np.sum([d['batch_seconds'].sum() for d in ds]) / len(th) * 1e3:.2f} ms per cosmology")
