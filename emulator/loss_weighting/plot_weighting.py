#!/usr/bin/env python3
"""
Figures for the loss-weighting sweep (reads results/weighting_10k.csv from eval_weighting.py):

  pareto.png          P(k) error vs gradient error per config (geometric mean over seeds,
                      whiskers = seed range); λ sweeps joined in λ order
  columns_heatmap.png each config's error per Jacobian column and P(k) metric, as a ratio to
                      the current default (raw pooled loss, λ = 1)

    ~/bin/crun -e discoeb python plot_weighting.py
"""
import csv
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
FAM = {  # family: (label, colour) in fixed categorical order
    "raw": ("current loss (pooled raw RMSE), λ sweep", "#257de0"),
    "logsum": ("logsum (scale-free, per column), λ sweep", "#f47230"),
    "pow1": ("equal relative column weights (α = 1), λ sweep", "#00b894"),
    "rawstopfn": ("current loss, stop on value error", "#f2a600"),
    "pow": ("half-way whitening (α = 0.5), λ = 1", "#ee7fac"),
}
COLS = ["omega_b", "omega_cdm", "h", "n_s", "lnAs", "z"]
CLAB = ["∂ω_b", "∂ω_cdm", "∂h", "∂n_s", "∂lnA_s", "∂z"]


def load():
    rows = list(csv.DictReader(open(os.path.join(RES, "weighting_10k.csv"))))
    for r in rows:
        for k in r:
            if k != "config":
                r[k] = float(r[k])
    agg = {}
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]
        keys = [k for k in rs[0] if k not in ("config", "seed")]
        agg[cfg] = {k: np.exp(np.mean([np.log(r[k]) for r in rs])) for k in keys}
        agg[cfg].update({k + "_lo": min(r[k] for r in rs) for k in keys})
        agg[cfg].update({k + "_hi": max(r[k] for r in rs) for k in keys})
        agg[cfg]["n"] = len(rs)
    return agg


def family(cfg):
    if cfg.startswith("vanilla"):
        return "vanilla", None
    m = re.match(r"(raw|logsum|pow[\d.]+|rawstopfn)_l([\d.]+)$", cfg)
    fam = m.group(1)
    if fam.startswith("pow"):
        fam = "pow1" if fam == "pow1" else "pow"
    return fam, float(m.group(2))


def style(ax):
    ax.set_facecolor(SURF)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9, which="both")
    ax.set_axisbelow(True)


def pareto(agg, out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor=SURF)
    for ax, yk, yl in zip(axes, ["E_quad", "E_geo"],
                          ["gradient error, quadrature mean of the 6 columns\n(dominated by the worst column)",
                           "gradient error, geometric mean of the 6 columns\n(every column's factor counts the same)"]):
        style(ax)
        for fam, (lab, c) in FAM.items():
            cfgs = sorted([k for k in agg if family(k)[0] == fam],
                          key=lambda k: (family(k)[1], k))
            if not cfgs:
                continue
            x = [agg[k]["median"] for k in cfgs]
            y = [agg[k][yk] for k in cfgs]
            if fam in ("raw", "logsum", "pow1"):
                ax.plot(x, y, color=c, lw=2, zorder=2)
            for k, xi, yi in zip(cfgs, x, y):
                ax.plot([agg[k]["median_lo"], agg[k]["median_hi"]], [yi, yi], color=c, lw=1, alpha=0.5)
                ax.plot([xi, xi], [agg[k][yk + "_lo"], agg[k][yk + "_hi"]], color=c, lw=1, alpha=0.5)
                ax.scatter([xi], [yi], s=70, color=c, edgecolor=SURF, lw=2, zorder=3,
                           label=lab if k == cfgs[0] else None)
                txt = (f"α={re.match(r'pow([\d.]+)', k).group(1)}" if fam == "pow"
                       else "" if fam == "rawstopfn" else f"λ={family(k)[1]:g}")
                ax.annotate(txt, (xi, yi), textcoords="offset points", xytext=(6, 5), fontsize=8, color=INK2)
        for k, mk in (("vanilla10k", "s"), ("vanilla100k", "D")):
            if k in agg:
                ax.scatter([agg[k]["median"]], [agg[k][yk]], s=60, marker=mk, color=INK2, zorder=3,
                           label=f"value-only, N = {k[7:]}")
        ax.set_xlabel("median |ΔP/P| (test set)", color=INK2, fontsize=9)
        ax.set_ylabel(yl, color=INK2, fontsize=9)
    axes[0].set_title("Trade-off at N = 10k: P(k) vs gradient accuracy", loc="left", fontsize=11, color=INK)
    axes[1].set_title("Same, with every gradient column weighted equally", loc="left", fontsize=11, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=4, frameon=False,
               fontsize=8, labelcolor=INK2)
    fig.suptitle("Sobolev loss weighting, N = 10k (dots = geometric mean of 3 seeds; whiskers = seed range; "
                 "lower-left is better)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)


def heatmap(agg, out, base="raw_l1"):
    order = [k for f in ("raw", "rawstopfn", "pow", "pow1", "logsum")
             for k in sorted([c for c in agg if family(c)[0] == f], key=lambda c: (family(c)[1], c))]
    order += [k for k in ("vanilla10k", "vanilla100k") if k in agg]
    metrics = [("median", "median\n|ΔP/P|"), ("max", "max\n|ΔP/P|")] + \
              [(f"E_{c}", l) for c, l in zip(COLS, CLAB)] + [("E_geo", "E_geo"), ("E_quad", "E_quad")]
    R = np.array([[agg[k][m] / agg[base][m] for m, _ in metrics] for k in order])
    L = np.log2(R)
    vmax = 3.0
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#b8292a"])
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(order) + 1.8), facecolor=SURF)
    ax.imshow(np.clip(L, -vmax, vmax), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            v = R[i, j]
            ax.text(j, i, f"{v:.2g}×", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(L[i, j]) > 1.8 else INK)
    labels = []
    for k in order:
        fam, lam = family(k)
        if fam == "raw":
            labels.append(f"current loss, λ={lam:g}")
        elif fam == "rawstopfn":
            labels.append("current loss, stop on value")
        elif fam == "logsum":
            labels.append(f"logsum, λ={lam:g}")
        elif fam == "pow":
            labels.append(f"whitening α={re.match(r'pow([0-9.]+)', k).group(1)}, λ=1")
        elif fam == "pow1":
            labels.append(f"equal relative weights (α=1), λ={lam:g}")
        else:
            labels.append(f"value-only, N = {k[7:]}")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=9, color=INK)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([l for _, l in metrics], fontsize=9, color=INK)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(metrics)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color=SURF, lw=2)
    ax.tick_params(which="both", length=0)
    fig.suptitle("Error relative to the current default (current loss, λ = 1), N = 10k: "
                 "blue = lower error, red = higher (geometric mean of seeds)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)


def main():
    agg = load()
    os.makedirs(os.path.join(RES, "figs"), exist_ok=True)
    pareto(agg, os.path.join(RES, "figs", "pareto.png"))
    heatmap(agg, os.path.join(RES, "figs", "columns_heatmap.png"))
    print("saved", os.path.join(RES, "figs"))


if __name__ == "__main__":
    main()
