#!/usr/bin/env python3
"""Side-by-side accuracy of our fork and upstream DISCO-EB v2.5 against CLASS (precise
settings, no fluid/streaming approximations) on the first 8 test cosmologies, our k grid
[h/Mpc] and each cosmology's own z. Reads results/*.npz written by class_ref.py,
tight_ours.py and bench_upstream.py accuracy."""
import glob
import os
import re
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
st = np.load(os.path.join(HERE, "..", "..", "training_data", "training_data_disco_eb_custom_k.npz"))
k = st["k_modes"]
n = 8
# reference: class_precise (HyRec, CLASS v3 default) or class_precise_recfast
ref_tag = sys.argv[1] if len(sys.argv) > 1 else "precise"
ref = np.load(os.path.join(R, f"class_{ref_tag}_{n}.npz"))["power_spectra"]
cands = {
    "ours, rtol 1e-4 (stored training data)": st["power_spectra"][:n],
    "ours, rtol 1e-6": f"ours_rtol1e-06_{n}.npz",
    "upstream v2.5 matched, rtol 1e-4": f"accuracy_matched_{n}_rtol0.0001.npz",
    "upstream v2.5 matched, rtol 1e-6": f"accuracy_matched_{n}_rtol1e-06.npz",
    "CLASS default precision": f"class_default_{n}.npz",
}
for path in sorted(glob.glob(os.path.join(R, f"accuracy_matched_L*_q*_{n}_rtol0.0001.npz")),
                   key=lambda p: tuple(map(int, re.findall(r"_L(\d+)_q(\d+)", p)[0]))):
    L, q = re.findall(r"_L(\d+)_q(\d+)", path)[0]
    cands[f"upstream lmax {L}, {q} nu bins, rtol 1e-4"] = os.path.basename(path)
if ref_tag != "precise" and os.path.exists(os.path.join(R, f"class_precise_{n}.npz")):
    cands["CLASS precise, HyRec (CLASS default)"] = f"class_precise_{n}.npz"
bands = [(1e-5, 1e-2), (1e-2, 0.1), (0.1, 1.0), (1.0, 10.0)]
print(f"|P/P_CLASS,{ref_tag} - 1| over {n} cosmologies x {len(k)} k  (median / max per k band [h/Mpc])")
print(f"{'':40s}" + "".join(f"{f'[{lo:g},{hi:g})':>22s}" for lo, hi in bands) + f"{'all':>22s}")
for name, src in cands.items():
    if isinstance(src, str):
        path = os.path.join(R, src)
        if not os.path.exists(path):
            print(f"{name:40s}  (missing {src})")
            continue
        d = np.load(path)
        P = d["power_spectra"] if "power_spectra" in d else 10.0 ** d["log10_pk"]
    else:
        P = src
    e = np.abs(P / ref - 1)
    cells = []
    for lo, hi in bands + [(0, np.inf)]:
        m = (k >= lo) & (k < hi)
        cells.append(f"{np.median(e[:, m]):.1e} / {e[:, m].max():.1e}")
    print(f"{name:40s}" + "".join(f"{c:>22s}" for c in cells))
