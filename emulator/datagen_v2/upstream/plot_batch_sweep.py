#!/usr/bin/env python3
"""
Plots of the upstream generator's batch-size sweep (results/batch_sweep.csv from
bench_batch_upstream.py): throughput, end-to-end GPU time for a 10k dataset (compile + run),
and peak GPU memory, for spectra and spectra + Jacobian. Run in the discoeb env:

    ~/bin/crun -e discoeb python plot_batch_sweep.py [--csv results/batch_sweep.csv]
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
C1, C2 = "#257de0", "#f47230"          # categorical slots 1, 2
TITLES = {"spec": "P(k) only", "jac": "P(k) + 6-column Jacobian"}
N_DATA = 10_000


def load(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for m in ("spec", "jac"):
        r = sorted([x for x in rows if x["mode"] == m], key=lambda x: int(x["B"]))
        ok = [x for x in r if x["status"] == "ok"]
        out[m] = dict(
            B=np.array([int(x["B"]) for x in ok]),
            thr=np.array([float(x["cosmo_per_s"]) for x in ok]),
            comp=np.array([float(x["compile_s"]) for x in ok]),
            mem=np.array([float(x["peak_gb"] or "nan") for x in ok]),
            fail=[(int(x["B"]), x["status"]) for x in r if x["status"] != "ok"])
    return out


def style(ax):
    ax.set_facecolor(SURF)
    ax.set_xscale("log", base=2)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.grid(False, axis="x")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(HERE, "results", "batch_sweep.csv"))
    p.add_argument("--out", default=os.path.join(HERE, "results", "batch_sweep.png"))
    a = p.parse_args()
    d = load(a.csv)

    fig, axes = plt.subplots(3, 2, figsize=(11, 10.5), facecolor=SURF)
    for col, m in enumerate(("spec", "jac")):
        r = d[m]
        if len(r["B"]) == 0:
            continue
        B, thr = r["B"], r["thr"]
        ib = int(np.argmax(thr))
        good = int(np.flatnonzero(thr >= 0.95 * thr[ib])[0])    # smallest B within 5% of best

        # 1. throughput
        ax = axes[0, col]
        style(ax)
        ax.plot(B, thr, color=C1, lw=2, marker="o", ms=8, mec=SURF, mew=2, zorder=3)
        ax.axhspan(0.95 * thr[ib], thr[ib], color=C1, alpha=0.08, lw=0)
        ax.annotate(f"max {thr[ib]:.1f}/s at B={B[ib]}", (B[ib], thr[ib]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9, color=INK)
        if good != ib:
            ax.annotate(f"within 5%: B={B[good]}", (B[good], thr[good]), textcoords="offset points",
                        xytext=(8, -16), ha="left", fontsize=9, color=INK2)
        for bf, st in r["fail"]:
            ax.plot([bf], [0], marker="x", ms=9, mew=2, color=INK2, clip_on=False)
            ax.annotate("OOM" if "RESOURCE" in st.upper() or "memory" in st.lower() else "failed",
                        (bf, 0), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=INK2)
        ax.set_ylim(0, thr.max() * 1.18)
        ax.set_title(f"{TITLES[m]}: throughput", loc="left", fontsize=11, color=INK)
        ax.set_ylabel("cosmologies / s (steady)", color=INK2, fontsize=9)

        # 2. end-to-end GPU time for a 10k dataset: compile + run (stacked)
        ax = axes[1, col]
        style(ax)
        run_min = N_DATA / thr / 60
        comp_min = r["comp"] / 60
        w = B * 0.45
        ax.bar(B, run_min, width=w, color=C1, edgecolor=SURF, lw=2, label="generation", zorder=3)
        ax.bar(B, comp_min, width=w, bottom=run_min, color=C2, edgecolor=SURF, lw=2,
               label="compile (once per job)", zorder=3)
        tot = run_min + comp_min
        it = int(np.argmin(tot))
        ax.annotate(f"min {tot[it]:.1f} min at B={B[it]}", (B[it], tot[it]), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=9, color=INK)
        ax.set_ylim(0, tot.max() * 1.5)   # headroom for the legend
        ax.set_title(f"{TITLES[m]}: GPU time for {N_DATA // 1000}k cosmologies", loc="left",
                     fontsize=11, color=INK)
        ax.set_ylabel("minutes", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")

        # 3. peak memory
        ax = axes[2, col]
        style(ax)
        ax.plot(B, r["mem"], color=C1, lw=2, marker="o", ms=8, mec=SURF, mew=2, zorder=3)
        ax.axhline(40, color=INK2, lw=1, ls="--")
        ax.annotate("A100 40 GB", (B[0], 40), textcoords="offset points", xytext=(2, -12),
                    fontsize=8, color=INK2)
        ax.set_ylim(0, max(44, np.nanmax(r["mem"]) * 1.15))
        ax.set_title(f"{TITLES[m]}: peak GPU memory", loc="left", fontsize=11, color=INK)
        ax.set_ylabel("GB", color=INK2, fontsize=9)
        ax.set_xlabel("batch size B (cosmologies per launch, × 420 k-modes)", color=INK2, fontsize=9)
        ticks = sorted(set(B.tolist()) | {bf for bf, _ in r["fail"]})
        for ax in axes[:, col]:
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(b) for b in ticks])
    fig.suptitle("Upstream DISCO-EB generator (fp64, own z per cosmology) — batch-size sweep, one A100-40GB",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(a.out, dpi=150, facecolor=SURF)
    print("saved", a.out)


if __name__ == "__main__":
    main()
