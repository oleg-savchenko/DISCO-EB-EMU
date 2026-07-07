#!/usr/bin/env python3
"""Interactive P(k) explorer for DISCO-EB training data.

The training set is a fixed collection of Latin-Hypercube-sampled cosmologies,
not a continuous function, so each slider move looks up the *nearest* sample
in the 6D parameter space (by scaled Euclidean distance) and plots its P(k)
curve. Requires an interactive matplotlib backend (e.g. TkAgg, Qt5Agg, or
`%matplotlib widget` in Jupyter) — run this locally or with X11/GUI
forwarding, not on a headless SLURM node.

On close, the current view (whatever slider state you left it on) is saved to
--output (default: training_data_explorer.png next to this script).

Usage:
    python visualize_training_data.py [--data PATH] [--n-background N] [--output PATH]
"""
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

PARAM_NAMES = [r'$\omega_b$', r'$\omega_{cdm}$', r'$h$', r'$n_s$',
               r'$\ln(10^{10}A_s)$', r'$z$']


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'training_data_10k.npz'))
    parser.add_argument('--n-background', type=int, default=300,
                         help='Number of faint context curves drawn behind the selected one (0 to disable)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'training_data_explorer.png'),
        help='Where to save the plot on close')
    args = parser.parse_args()

    d = np.load(args.data)
    params = d['cosmo_params_samples']  # (N, 6)
    k = d['k_modes']                    # (420,)
    Pk = d['power_spectra']             # (N, 420)
    n_samples = params.shape[0]

    lo = params.min(axis=0)
    hi = params.max(axis=0)
    span = hi - lo
    span[span == 0] = 1.0

    def nearest_index(target):
        diff = (params - target) / span
        return int(np.argmin(np.sum(diff ** 2, axis=1)))

    rng = np.random.default_rng(args.seed)
    if args.n_background > 0:
        bg_idx = rng.choice(n_samples, size=min(args.n_background, n_samples), replace=False)
    else:
        bg_idx = np.array([], dtype=int)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    plt.subplots_adjust(left=0.1, right=0.95, bottom=0.46, top=0.93)

    for i in bg_idx:
        ax.loglog(k, Pk[i], color='gray', lw=0.5, alpha=0.15, zorder=1)

    init_idx = nearest_index(params.mean(axis=0))
    (line,) = ax.loglog(k, Pk[init_idx], color='crimson', lw=2.2, zorder=3,
                         label='closest training sample')

    ax.set_xlabel(r'$k$ [h/Mpc]')
    ax.set_ylabel(r'$P(k)$ [(Mpc/h)$^3$]')
    ax.set_title(f'DISCO-EB training data explorer  (n={n_samples} samples)')
    ax.grid(True, which='both', ls='--', lw=0.4)
    ax.legend(loc='lower left')

    info_text = ax.text(0.98, 0.97, '', transform=ax.transAxes, ha='right', va='top',
                         fontsize=8, family='monospace',
                         bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.85))

    n_params = params.shape[1]
    slot_h, gap, bottom0 = 0.03, 0.008, 0.06
    sliders = []
    for i in range(n_params):
        rect = plt.axes([0.25, bottom0 + i * (slot_h + gap), 0.5, slot_h])
        s = Slider(rect, PARAM_NAMES[i], lo[i], hi[i], valinit=params[init_idx, i])
        sliders.append(s)

    reset_ax = plt.axes([0.87, bottom0 + n_params * (slot_h + gap) - 0.01, 0.08, 0.045])
    reset_button = Button(reset_ax, 'Reset')

    def update(_val=None):
        target = np.array([s.val for s in sliders])
        idx = nearest_index(target)
        line.set_ydata(Pk[idx])
        actual = params[idx]
        info_text.set_text(
            f'closest sample #{idx}\n' +
            '\n'.join(f'{n}: {v:.4g}' for n, v in zip(PARAM_NAMES, actual))
        )
        fig.canvas.draw_idle()

    for s in sliders:
        s.on_changed(update)

    def reset(_event):
        for s, v in zip(sliders, params[init_idx]):
            s.set_val(v)

    reset_button.on_clicked(reset)

    update()
    plt.show()

    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f'Saved plot to {args.output}')


if __name__ == '__main__':
    main()
