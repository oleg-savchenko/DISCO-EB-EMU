#!/usr/bin/env python3
"""
Lockstep-efficiency analysis of the per-(cosmology, k) step-count table written by
`bench.py profile` (results/step_table.npz).

A vmapped while_loop over a set of lanes runs max(steps) iterations and pays for every
lane in each of them, so a packing of lanes into while-loops ("chunks") costs
    cost = sum_chunks  max_steps(chunk) * n_lanes(chunk),
and its efficiency is  sum(steps) / cost  (1 = no masked work).

Strategies compared (all exact: they only change which lanes share a loop):
  current        chunks = batches of B cosmologies x all k
  k-buckets G    each batch split into G contiguous k-ranges
  sort-z         cosmologies sorted by z before batching (+ k-buckets)
  global-sort L  all lanes of a pool sorted by a predictor, cut into chunks of L lanes
                 (predictor: oracle = the true steps; kt = k[1/Mpc] * tau_out)
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "results", "step_table.npz"))
S = d["steps"].astype(float)          # (N_cosmo, N_k)
theta, k_h = d["theta"], d["k_h"]
N, Nk = S.shape
h, z = theta[:, 2], theta[:, 5]


def eff(chunks):
    work = sum(c.size for c in chunks)
    cost = sum(c.max() * c.size for c in chunks)
    return S.sum() / cost if work else np.nan


def current(B, G=1, order=None):
    idx = np.arange(N) if order is None else order
    chunks = []
    for s in range(0, N, B):
        rows = S[idx[s:s + B]]
        for kb in np.array_split(np.arange(Nk), G):
            chunks.append(rows[:, kb])
    return eff(chunks)


def global_sort(L, key):
    flat, kf = S.ravel(), key.ravel()
    o = np.argsort(kf, kind="stable")
    return eff([flat[o[s:s + L]] for s in range(0, flat.size, L)])


print(f"table: {N} cosmologies x {Nk} k; steps mean {S.mean():.0f}, median "
      f"{np.median(S):.0f}, max {S.max():.0f}; total lane-steps {S.sum():.3g}")
print("\nper-k-decile mean steps:", np.round([S[:, s].mean() for s in np.array_split(np.arange(Nk), 10)]).astype(int))
cz = np.corrcoef(z, S.mean(1))[0, 1]
print(f"corr(z, mean steps per cosmology) = {cz:+.2f}")

print("\nstrategy                         efficiency   speed-up vs current(B=32)")
base = current(32)
rows = [("current B=32", base), ("current B=64", current(64))]
for G in (2, 4, 8):
    rows.append((f"k-buckets G={G}, B=32", current(32, G)))
oz = np.argsort(z)
for G in (1, 4, 8):
    rows.append((f"sort-z + k-buckets G={G}, B=32", current(32, G, oz)))

# predictor: k [1/Mpc] * tau_out needs tau_out; approximate tau_out ordering by z
# within the pool via the exact conformal time if stored, else by (k*h, -z)
kt = (h[:, None] * k_h[None, :]) * (1.0 / (1.0 + z[:, None])) ** 0.5  # monotone proxy
for L in (2048, 4096, 8192, 13440):
    rows.append((f"global-sort oracle, L={L}", global_sort(L, S)))
    rows.append((f"global-sort k*proxy(z), L={L}", global_sort(L, kt)))
for name, e in rows:
    print(f"  {name:32s} {e:8.3f}   {e / base:6.2f}x")


# ── learned predictor: per-k regression of log(steps) on cosmology ─────────────
def features(th):
    z_, h_, oc, ob = th[:, 5], th[:, 2], th[:, 1], th[:, 0]
    return np.stack([np.ones_like(z_), z_, z_ ** 2, np.log1p(z_), h_, oc, ob], axis=1)


def fit_predictor(th, steps):
    X = features(th)                                    # (n, f)
    coef, *_ = np.linalg.lstsq(X, np.log(steps), rcond=None)   # (f, Nk)
    return coef


def predict(coef, th):
    return np.exp(features(th) @ coef)                  # (n, Nk)


ntr = 64
coef = fit_predictor(theta[:ntr], S[:ntr])
Pte = predict(coef, theta[ntr:])
Ste = S[ntr:]
err = np.abs(np.log(Pte / Ste))
print(f"\nlearned predictor (fit on {ntr}, test on {N - ntr}): median |log ratio| "
      f"{np.median(err):.3f}, p95 {np.percentile(err, 95):.3f}")


def eff_sub(Ssub, key, L):
    flat, kf = Ssub.ravel(), key.ravel()
    o = np.argsort(kf, kind="stable")
    ch = [flat[o[s:s + L]] for s in range(0, flat.size, L)]
    return flat.sum() / sum(c.max() * c.size for c in ch)


base_te = np.mean([Ste[i:i + 32].mean() / Ste[i:i + 32].max() for i in range(0, len(Ste), 32)])
print(f"held-out pool of {N - ntr} cosmologies; current B=32 efficiency {base_te:.3f}")
for L in (1024, 2048, 4096, 8192):
    e_or, e_pr = eff_sub(Ste, Ste, L), eff_sub(Ste, Pte, L)
    print(f"  L={L:5d}: oracle {e_or:.3f} ({e_or / base_te:.2f}x)   learned {e_pr:.3f} ({e_pr / base_te:.2f}x)")
coef_all = fit_predictor(theta, S)
np.savez(os.path.join(HERE, "results", "step_predictor.npz"), coef=coef_all)
print("saved results/step_predictor.npz (fit on all", N, "cosmologies)")
