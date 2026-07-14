#!/usr/bin/env python3
"""
plot_equal_gpu_time.py — Compare emulator training modes at EQUAL GPU
generation budget, not equal N_train.

Series (accuracy values are measured; only the time axis differs between the
two sobolev curves):
  standard        — P(k)-only data, t = t_pk(N)            (bs=128 model)
  factorized      — same generation cost as standard; accuracy from the
                    factorized sweep (emulator/train_factorized.py)
  sobolev (v1)    — t = t_pk(N) + t_jac(N), production jacfwd generator (bs=8)
  sobolev (V7)    — t = t_pk(N) + t_jac_V7(N), shared-LU 3-lane generator
                    (bs=32; measured compile 428.8 s first call, 76.31 s/batch)

Inputs (all read-only):
  emulator/runs/scaling_analysis/scaling_sweep_n_train.csv
  emulator/runs/scaling_analysis/scaling_sweep_n_train_v7_estimate.csv
  emulator/runs/scaling_analysis_factorized/scaling_sweep_with_factorized.csv

Output (new files only):
  emulator/runs/scaling_analysis_v7/equal_gpu_time_comparison.png
  emulator/runs/scaling_analysis_v7/equal_gpu_time_comparison.csv
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
ORIG = os.path.join(BASE, 'scaling_analysis', 'scaling_sweep_n_train.csv')
V7   = os.path.join(BASE, 'scaling_analysis', 'scaling_sweep_n_train_v7_estimate.csv')
FACT = os.path.join(BASE, 'scaling_analysis_factorized', 'scaling_sweep_with_factorized.csv')
OUTD = os.path.join(BASE, 'scaling_analysis_v7')

OMEGA_COLS = ['rmse_jac_omega_b', 'rmse_jac_omega_cdm', 'rmse_jac_h']

# entity-fixed hues (repo convention); sobolev variants share the hue
COLOR = {'standard': '#2196F3', 'sobolev': '#FF5722', 'factorized': '#4CAF50'}
INK, MUTED = '#212121', '#757575'


def read_rows(path):
    with open(path) as f:
        return [{k: (v if k == 'mode' else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def series(rows, mode, tkey, ykey):
    sub = sorted([r for r in rows if r['mode'] == mode],
                 key=lambda r: r['n_train'])
    return (np.array([r['n_train'] for r in sub]),
            np.array([r[tkey] for r in sub]),
            np.array([r[ykey] for r in sub]))


def main():
    orig = read_rows(ORIG)
    v7   = {int(r['n_train']): r['gpu_time_s'] for r in read_rows(V7)}
    fact = read_rows(FACT)

    def jac_mean(row):
        return float(np.mean([row[c] for c in OMEGA_COLS]))

    curves = {}  # name -> (t, pk_rms, jac_rms, N)
    n, t, y = series(orig, 'standard', 'gpu_time_s', 'rms_frac_pk')
    jm = np.array([jac_mean(r) for r in sorted(
        [r for r in orig if r['mode'] == 'standard'], key=lambda r: r['n_train'])])
    curves['standard'] = (t, y, jm, n)
    t_pk = dict(zip(n.astype(int), t))          # factorized shares this cost

    n, _, y = series(fact, 'factorized', 'gpu_time_s', 'rms_frac_pk')
    jm = np.array([jac_mean(r) for r in sorted(
        [r for r in fact if r['mode'] == 'factorized'], key=lambda r: r['n_train'])])
    tf = np.array([t_pk[int(N)] for N in n])
    curves['factorized'] = (tf, y, jm, n)

    n, t, y = series(orig, 'sobolev', 'gpu_time_s', 'rms_frac_pk')
    jm = np.array([jac_mean(r) for r in sorted(
        [r for r in orig if r['mode'] == 'sobolev'], key=lambda r: r['n_train'])])
    curves['sobolev (v1 gen.)'] = (t, y, jm, n)
    tv7 = np.array([v7[int(N)] for N in n])
    curves['sobolev (V7 gen.)'] = (tv7, y, jm, n)

    style = {
        'standard':          dict(color=COLOR['standard'],  ls='-',  marker='o'),
        'factorized':        dict(color=COLOR['factorized'], ls='-',  marker='s'),
        'sobolev (v1 gen.)': dict(color=COLOR['sobolev'],   ls='--', marker='^'),
        'sobolev (V7 gen.)': dict(color=COLOR['sobolev'],   ls='-',  marker='D'),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for name, (t, y, jm, _) in curves.items():
        ax1.loglog(t / 3600, y,  lw=2, ms=5.5, **style[name], label=name)
        ax2.loglog(t / 3600, jm, lw=2, ms=5.5, **style[name], label=name)

    # reference budget: what a standard 10k dataset costs
    t_ref = curves['standard'][0][-1] / 3600
    for ax in (ax1, ax2):
        ax.axvline(t_ref, color=MUTED, lw=1, ls=':')
        ax.grid(True, which='both', ls='--', lw=0.35, color='#BDBDBD', alpha=0.6)
        ax.set_xlabel('GPU generation time [h]', color=INK)
        ax.tick_params(colors=INK)
    ax1.annotate('budget of\nstandard 10k', xy=(t_ref, ax1.get_ylim()[1]),
                 xytext=(t_ref * 1.12, 1.25e-2), fontsize=8.5, color=MUTED)
    ax1.set_ylabel('RMS fractional P(k) error', color=INK)
    ax2.set_ylabel(r'Jacobian RMSE (mean over $\omega_b,\ \omega_{cdm},\ h$)',
                   color=INK)
    ax1.set_title('P(k) accuracy per GPU-hour of data generation', color=INK)
    ax2.set_title('Gradient accuracy per GPU-hour', color=INK)
    ax1.legend(frameon=False, fontsize=9)
    fig.suptitle('Emulator accuracy at equal generation budget '
                 '(same measured accuracies; time axis per generation method)',
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    os.makedirs(OUTD, exist_ok=True)
    png = os.path.join(OUTD, 'equal_gpu_time_comparison.png')
    fig.savefig(png, dpi=150)
    print(f"Plot → {png}")

    # flat CSV of the plotted series
    out = os.path.join(OUTD, 'equal_gpu_time_comparison.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['mode', 'n_train', 'gpu_time_s', 'rms_frac_pk',
                    'rmse_jac_mean_omegas'])
        for name, (t, y, jm, n) in curves.items():
            for i in range(len(n)):
                w.writerow([name, int(n[i]), round(float(t[i]), 2),
                            float(y[i]), float(jm[i])])
    print(f"CSV  → {out}")

    # console: equal-budget crossings
    print("\nP(k) error at equal budget (log-log interpolation):")
    budgets = [3600, 7200, 13904, 24000, 38140]
    print(f"{'budget':>9}" + "".join(f"{k:>20}" for k in curves))
    for B in budgets:
        vals = []
        for name, (t, y, _, _) in curves.items():
            if B < t[0] * 0.999:
                vals.append('—')
            else:
                Bc = min(B, t[-1])
                vals.append(f"{np.exp(np.interp(np.log(Bc), np.log(t), np.log(y))):.2e}"
                            + ('*' if B > t[-1] else ''))
        print(f"{B / 3600:>8.1f}h" + "".join(f"{v:>20}" for v in vals))
    print("(* = curve exhausted: value at its largest measured N)")


if __name__ == '__main__':
    main()
