#!/usr/bin/env python3
"""
Figures for the upstream-data study (run in the discoeb env, CPU is fine):

  study_accuracy.png    P(k) and gradient error vs N and vs GPU time, value-only vs Sobolev
  study_columns.png     per-parameter gradient error vs N
  generation_speed.png  throughput of the three generators (production, datagen_v2, upstream)
  truncation.png        upstream speed and accuracy vs CLASS against lmax

    ~/bin/crun -e discoeb python plot_study.py --study results/study_old_code.csv
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # categorical slots 1-4, fixed order
ALL_MODES = {  # fixed categorical order
    "vanilla": ("value-only", SLOTS[0]),
    "sobolev": ("Sobolev, current loss (raw units)", SLOTS[1]),
    "sobolev_w": ("Sobolev, equal relative column weights (α = 1)", SLOTS[2]),
    "vanilla_fac": ("value-only, factorized (n_s, A_s exact)", "#6a4ce2"),
    "sobolev_fac": ("Sobolev α = 1, factorized (n_s, A_s exact)", "#ee7fac"),
}
MODE = dict(ALL_MODES)
LABEL_OFFSET = {"vanilla": (6, 4), "sobolev": (6, -12), "sobolev_w": (-30, 4),
                "vanilla_fac": (6, 4), "sobolev_fac": (-30, -12)}
PNAMES = ["ω_b", "ω_cdm", "h", "n_s", "ln10¹⁰A_s", "z"]


def style(ax, logx=True, logy=True):
    ax.set_facecolor(SURF)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(False, which="minor")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9, which="both")
    ax.set_axisbelow(True)


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=11, color=INK)


def label(ax, x, y):
    ax.set_xlabel(x, color=INK2, fontsize=9)
    ax.set_ylabel(y, color=INK2, fontsize=9)


def load_study(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            if k not in ("mode",):
                r[k] = float(v)
    return rows


def merge_replicas(rows, extra):
    """Add replica runs (same maths, other GPU run) with the GPU time of their matching row."""
    t = {(r["mode"], r["n_train"], r["seed"]): (r["train_s"], r["gpu_s"]) for r in rows}
    out = list(rows)
    for r in extra:
        key = (r["mode"], r["n_train"], r["seed"])
        if key in t:
            r = dict(r, train_s=t[key][0], gpu_s=t[key][1])
            out.append(r)
    return out


def series(rows, mode, xkey, ykey):
    """Per-seed points and the per-N geometric mean."""
    rs = [r for r in rows if r["mode"] == mode]
    pts = np.array([(r[xkey], r[ykey]) for r in rs])
    ns = sorted(set(r["n_train"] for r in rs))
    mean = np.array([(np.mean([r[xkey] for r in rs if r["n_train"] == n]),
                      np.exp(np.mean([np.log(r[ykey]) for r in rs if r["n_train"] == n]))) for n in ns])
    return pts, mean, ns


def fig_accuracy(rows, out, note):
    metrics = [("median", "median |ΔP/P|"), ("max", "max |ΔP/P|"),
               ("E_deriv", "gradient error  RMS(ΔJ)/RMS(J)")]
    xs = [("n_train", "training cosmologies N (incl. 10% validation)"),
          ("gpu_s", "GPU time: generation + training [s]")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), facecolor=SURF)
    for i, (xk, xl) in enumerate(xs):
        for j, (yk, yl) in enumerate(metrics):
            ax = axes[i, j]
            style(ax)
            for mode, (name, c) in MODE.items():
                pts, mean, ns = series(rows, mode, xk, yk)
                if len(pts) == 0:
                    continue
                ax.plot(mean[:, 0], mean[:, 1], color=c, lw=2, zorder=2, label=name)
                ax.scatter(pts[:, 0], pts[:, 1], s=64, color=c, edgecolor=SURF, lw=2, zorder=3)
                if i == 1:      # label the GPU-time points with N
                    for (x, y), n in zip(mean, ns):
                        ax.annotate(f"{n / 1000:g}k", (x, y), textcoords="offset points",
                                    xytext=LABEL_OFFSET[mode],
                                    fontsize=8, color=INK2)
            title(ax, f"{yl.split('  ')[0]} vs {'N' if i == 0 else 'GPU time'}")
            label(ax, xl, yl)

    fig.suptitle("Value-only vs Sobolev training on upstream DISCO-EB data "
                 "(4096-cosmology test set; line = geometric mean of the runs)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, note, fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)


def fig_columns(rows, out, xkey="n_train"):
    """Per-parameter gradient error vs N (xkey='n_train') or vs GPU time (xkey='gpu_s')."""
    cols = [k for k in rows[0] if k.startswith("E_") and k != "E_deriv"]
    vs_time = xkey == "gpu_s"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), facecolor=SURF)
    for ax, ck, pn in zip(axes.flat, cols, PNAMES):
        style(ax)
        for mode, (name, c) in MODE.items():
            pts, mean, ns = series(rows, mode, xkey, ck)
            if len(pts) == 0:
                continue
            ax.plot(mean[:, 0], mean[:, 1], color=c, lw=2, label=name)
            ax.scatter(pts[:, 0], pts[:, 1], s=56, color=c, edgecolor=SURF, lw=2, zorder=3)
            if vs_time:         # label the points with N
                for (x, y), n in zip(mean, ns):
                    ax.annotate(f"{n / 1000:g}k", (x, y), textcoords="offset points",
                                xytext=LABEL_OFFSET[mode],
                                fontsize=8, color=INK2)
        title(ax, f"∂ log P / ∂{pn}")
        label(ax, "GPU time: generation + training [s]" if vs_time else "N", "RMS(ΔJ) / RMS(J)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=3, frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.suptitle("Gradient error per parameter vs " +
                 ("GPU time (generation + compile + training, one A100)" if vs_time
                  else "training-set size"), x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)


def fig_generation(out):
    # measured steady throughput on one A100-40GB (cosmologies per second)
    groups = [("P(k) only", [("production (lockstep, our fork)", 0.71),
                             ("datagen_v2 (sorted lanes, our fork)", 2.66),
                             ("upstream DISCO-EB v2.5 (modax)", 131.3)]),
              ("P(k) + 6-column Jacobian", [("production + V7 Jacobians", 0.27),
                                            ("datagen_v2 one-pass P+J", 1.73),
                                            ("upstream, batched jvp + exact z", 16.8)])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), facecolor=SURF)
    for ax, (g, bars) in zip(axes, groups):
        style(ax, logx=True, logy=False)
        ax.grid(False, axis="y")
        names = [b[0] for b in bars][::-1]
        vals = [b[1] for b in bars][::-1]
        y = np.arange(len(vals))
        ax.barh(y, vals, height=0.55, color=SLOTS[0], edgecolor=SURF, lw=2, zorder=3)
        for yi, v in zip(y, vals):
            t10k = 1e4 / v
            tt = f"{t10k / 3600:.1f} h" if t10k > 3600 else f"{t10k / 60:.0f} min"
            ax.annotate(f"{v:g}/s  ·  10k in {tt}", (v, yi), textcoords="offset points",
                        xytext=(6, 0), va="center", fontsize=9, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9, color=INK)
        ax.set_xlim(0.1, 3e4)
        title(ax, g)
        ax.set_xlabel("cosmologies / s (log scale)", color=INK2, fontsize=9)
    fig.suptitle("Training-data generation throughput, fp64, rtol 1e-4, 420 k-modes, one A100-40GB",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)


def fig_truncation(out):
    st = np.load(os.path.join(HERE, "..", "..", "training_data", "training_data_disco_eb_custom_k.npz"))
    k = st["k_modes"]
    ref = np.load(os.path.join(RES, "class_precise_8.npz"))["power_spectra"]
    cfg = [(11, 3, "accuracy_matched_8_rtol0.0001.npz"), (15, 3, None), (20, 3, None), (30, 3, None)]
    speed = {11: 137.6, 15: 93.0, 20: 73.3, 30: 44.6}          # cosmo/s, B=256, own z
    bands = [((1e-5, 1e-2), "k < 0.01"), ((1e-2, 0.1), "0.01–0.1"), ((0.1, 1.0), "0.1–1"),
             ((1.0, 10.0), "1–10 h/Mpc")]
    L = [c[0] for c in cfg]
    err = np.zeros((len(cfg), len(bands)))
    for i, (l, q, f) in enumerate(cfg):
        f = f or f"accuracy_matched_L{l}_q{q}_8_rtol0.0001.npz"
        P = 10 ** np.load(os.path.join(RES, f))["log10_pk"]
        e = np.abs(P / ref - 1)
        for j, ((lo, hi), _) in enumerate(bands):
            err[i, j] = e[:, (k >= lo) & (k < hi)].max()
    ours = np.abs(st["power_spectra"][:8] / ref - 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=SURF)
    ax = axes[0]
    style(ax, logx=False, logy=False)
    ax.plot(L, [speed[l] for l in L], color=SLOTS[0], lw=2, marker="o", ms=8, mec=SURF, mew=2)
    for l in L:
        ax.annotate(f"{speed[l]:.0f}/s", (l, speed[l]), textcoords="offset points", xytext=(6, 4),
                    fontsize=9, color=INK)
    ax.set_ylim(0, 160)
    ax.set_xticks(L)
    title(ax, "Upstream spectra throughput vs ℓmax")
    label(ax, "ℓmax (photons, polarisation, massless and massive ν)", "cosmologies / s")
    ax = axes[1]
    style(ax, logx=False, logy=True)
    for j, (_, bl) in enumerate(bands):
        ax.plot(L, err[:, j], color=SLOTS[j], lw=2, marker="o", ms=8, mec=SURF, mew=2, label=bl)
        dy = {1: -9, 3: 7}.get(j, 0)          # the three upper bands end close together
        ax.annotate(bl, (L[-1], err[-1, j]), textcoords="offset points", xytext=(8, dy),
                    va="center", fontsize=8, color=INK2)
    ax.axhline(ours.max(), color=INK2, lw=1, ls="--")
    ax.annotate("our fork (stored data), max over all k", (L[-1], ours.max()), textcoords="offset points",
                xytext=(0, 5), ha="right", fontsize=8, color=INK2)
    ax.set_xticks(L)
    ax.set_xlim(10, 36)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower center",
              bbox_to_anchor=(0.5, 0.1), ncol=4)
    title(ax, "Max |P/P_CLASS − 1| per k band vs ℓmax")
    label(ax, "ℓmax", "max relative error (8 cosmologies)")
    fig.suptitle("Raising ℓmax costs speed and does not converge to CLASS (residual ~0.4% at k > 0.1)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", default=os.path.join(RES, "study_fixed.csv"))
    p.add_argument("--replicas", default=os.path.join(RES, "study_old_code.csv"),
                   help="runs of the same configs from another GPU run, added as extra replicas")
    p.add_argument("--modes", nargs="+", default=None,
                   help="subset of modes to draw (default: all with data)")
    p.add_argument("--tag", default="", help="suffix for the output file names")
    p.add_argument("--fac", default=os.path.join(RES, "study_fac.csv"),
                   help="factorized runs (eval_study.py on runs/upstream_study_fac)")
    p.add_argument("--extra", default=os.path.join(RES, "study_pow1.csv"),
                   help="Sobolev runs with --jac-norm power --jac-alpha 1, plotted as their own mode")
    p.add_argument("--outdir", default=os.path.join(RES, "figs"))
    p.add_argument("--note", default="Dots: value-only and current-loss Sobolev = 2 seeds x 2 GPU runs (Sobolev 10k: 2); "
                   "α = 1 Sobolev (λ = 1) = 3 seeds. GPU time: steady generation + compile + training, one A100-40GB.")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rows = load_study(a.study)
    if a.replicas and os.path.exists(a.replicas):
        rows = merge_replicas(rows, load_study(a.replicas))
    if a.extra and os.path.exists(a.extra):
        rows += [dict(r, mode="sobolev_w") for r in load_study(a.extra)]
    if a.fac and os.path.exists(a.fac):
        rows += [dict(r, mode=r["mode"] + "_fac") for r in load_study(a.fac)]
    present = {r["mode"] for r in rows}
    MODE.clear()
    MODE.update({m: v for m, v in ALL_MODES.items()
                 if m in present and (a.modes is None or m in a.modes)})
    fig_accuracy(rows, os.path.join(a.outdir, f"study_accuracy{a.tag}.png"), a.note)
    fig_columns(rows, os.path.join(a.outdir, f"study_columns{a.tag}.png"))
    fig_columns(rows, os.path.join(a.outdir, f"study_columns_gpu_time{a.tag}.png"), xkey="gpu_s")
    fig_generation(os.path.join(a.outdir, "generation_speed.png"))
    fig_truncation(os.path.join(a.outdir, "truncation.png"))
    print("saved to", a.outdir)


if __name__ == "__main__":
    main()
