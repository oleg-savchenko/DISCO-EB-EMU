import itertools
import json
import os

import jax
import jax.numpy as jnp
from jax import config
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import qmc

try:
    from discoeb.background import evolve_background
    from discoeb.perturbations import evolve_perturbations, get_power
    _DISCOEB_AVAILABLE = True
except ModuleNotFoundError:
    _DISCOEB_AVAILABLE = False

config.update("jax_enable_x64", True)

COSMO_PARAM_NAMES = ['omega_b', 'omega_cdm', 'h', 'n_s', 'ln10^{10}A_s', 'z']

DEFAULT_BOUNDS = np.array([
    [0.01865, 0.02625],  # omega_b
    [0.05,    0.255  ],  # omega_cdm
    [0.64,    0.82   ],  # h
    [0.84,    1.1    ],  # n_s
    [1.61,    3.91   ],  # ln10^{10}A_s
    [0.0,     5.0    ],  # z
])


def generate_lhs_samples(n_samples, bounds_array, seed=None):
    """Latin Hypercube sampling over a (n_dimensions, 2) bounds array."""
    bounds_array = np.asarray(bounds_array)
    if bounds_array.ndim != 2 or bounds_array.shape[1] != 2:
        raise ValueError("bounds_array must be of shape (n_dimensions, 2)")
    sampler = qmc.LatinHypercube(d=bounds_array.shape[0], seed=seed)
    return qmc.scale(sampler.random(n=n_samples), bounds_array[:, 0], bounds_array[:, 1])


def _compute_matter_power_impl(cosmo_params, kmodes_in_Mpc_h):
    """Return (Pk [(Mpc/h)^3], k [h/Mpc]) for a single parameter set."""
    ob_h2, omc_h2, h, ns, lnAs, z = cosmo_params
    Neff = 3.046
    N_nu_mass = 1.0
    Tnu = (4.0 / 11.0) ** (1.0 / 3.0)
    param = {
        'Omegam':  (omc_h2 + ob_h2) / h**2,
        'Omegab':  ob_h2 / h**2,
        'w_DE_0':  -0.99,
        'w_DE_a':  0.0,
        'cs2_DE':  0.99,
        'Omegak':  0.0,
        'A_s':     jnp.exp(lnAs) * 1e-10,
        'n_s':     ns,
        'H0':      h * 100,
        'Tcmb':    2.72548,
        'YHe':     0.248,
        'Neff':    Neff - N_nu_mass * (Tnu / ((4.0 / 11.0) ** (1.0 / 3.0))) ** 4,
        'Nmnu':    N_nu_mass,
        'mnu':     0.06,
        'k_p':     0.05,
    }
    param_bg = evolve_background(param=param, thermo_module='RECFAST')
    y, kmodes, param_bg = evolve_perturbations(
        param=param_bg, kmodes=h * kmodes_in_Mpc_h,
        aexp_out=jnp.array([1.0 / (1.0 + z)]),
        lmaxg=11, lmaxgp=11, lmaxr=11, lmaxnu=11,
        nqmax=3, max_steps=2048, rtol=1e-4, atol=1e-4,
    )
    Pk = get_power(k=kmodes, y=y[:, 0, :], idx=4, param=param_bg)
    return Pk * h**3, kmodes_in_Mpc_h


# Single-sample JIT: useful for debugging/correctness checks
compute_matter_power = jax.jit(_compute_matter_power_impl)

# Batched JIT: one compilation boundary per batch shape — the production path
_batched_impl = jax.jit(jax.vmap(_compute_matter_power_impl, in_axes=(0, None)))


def compute_matter_power_batched(cosmo_params_batch, kmodes_in_Mpc_h):
    """Vectorised wrapper over a batch of parameter sets."""
    Pk_batch, _ = _batched_impl(cosmo_params_batch, kmodes_in_Mpc_h)
    return Pk_batch, kmodes_in_Mpc_h


def plot_power_spectra(k, Pks, output=None):
    """Plot all P(k) curves (notebook cell 23 style)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    n = len(Pks)
    for i in range(n):
        ax.loglog(k, Pks[i], lw=1.5, alpha=0.7,
                  label=f'Sample #{i}' if n <= 10 else None)
    ax.set_xlabel(r'$k$ [h/Mpc]')
    ax.set_ylabel(r'$P(k)$ [(Mpc/h)$^3$]')
    ax.set_title('Matter power spectra for different cosmological parameters')
    ax.grid(True, which='both', ls='--', lw=0.5)
    if n <= 10:
        ax.legend()
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def _format_duration(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s   = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def _coerce_for_json(v):
    """Make v JSON-serialisable (best-effort)."""
    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_coerce_for_json(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _coerce_for_json(val) for k, val in v.items()}
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def plot_training_curves(
    history,
    save_path,
    config=None,
    train_time_seconds=None,
    title='',
):
    """Plot training/validation loss + LR schedule, with optional config panel.

    Parameters
    ----------
    history : dict
        Per-epoch lists. Required: ``train_loss``, ``val_loss``.
        Optional: ``lr`` (drawn on the LR panel).
    save_path : str
        Full path where the figure will be saved.
    config : dict, optional
        Run config shown as a side panel (key:value, monospace).
    train_time_seconds : float, optional
        Total wall-clock training time — annotated on both panels.
    title : str
        Figure suptitle.
    """
    train_loss = np.asarray(history.get('train_loss', []), dtype=float)
    val_loss   = np.asarray(history.get('val_loss',   []), dtype=float)
    if train_loss.size == 0 or val_loss.size == 0:
        print(f"plot_training_curves: train_loss/val_loss empty — skipping {save_path}")
        return

    epochs     = np.arange(1, len(train_loss) + 1)
    val_epochs = np.arange(1, len(val_loss)   + 1)

    # Layout
    if config is not None:
        fig = plt.figure(figsize=(13, 4), constrained_layout=True)
        gs  = fig.add_gridspec(1, 3, width_ratios=[2, 2, 0.9])
        ax_loss   = fig.add_subplot(gs[0, 0])
        ax_lr     = fig.add_subplot(gs[0, 1])
        ax_config = fig.add_subplot(gs[0, 2])
    else:
        fig, (ax_loss, ax_lr) = plt.subplots(1, 2, figsize=(10, 4),
                                              constrained_layout=True)
        ax_config = None

    # Loss panel
    ax_loss.plot(epochs,     train_loss, label='Train loss',      linewidth=1.6)
    ax_loss.plot(val_epochs, val_loss,   label='Val loss',        linewidth=1.6,
                 linestyle='--')

    best = int(np.argmin(val_loss))
    ax_loss.scatter(val_epochs[best], val_loss[best],
                    marker='*', s=160, color='goldenrod', zorder=10,
                    label=f'Best val: {val_loss[best]:.4f} (epoch {val_epochs[best]})')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.legend(loc='best', fontsize=8)
    ax_loss.grid(alpha=0.15)
    ax_loss.set_title('Training & validation loss')
    if train_time_seconds is not None:
        ax_loss.text(0.99, 0.98, f"Train time: {_format_duration(train_time_seconds)}",
                     transform=ax_loss.transAxes, fontsize=8,
                     ha='right', va='top',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                               edgecolor='#bbbbbb', alpha=0.85))

    # LR panel
    lr = np.asarray(history.get('lr', []), dtype=float)
    if lr.size > 0:
        ax_lr.plot(np.arange(1, len(lr) + 1), lr, marker='o', markersize=3,
                   linewidth=1.4)
        ax_lr.set_yscale('log')
    ax_lr.set_xlabel('Epoch')
    ax_lr.set_ylabel('Learning rate')
    ax_lr.grid(alpha=0.15, which='both')
    ax_lr.set_title('LR schedule')
    if train_time_seconds is not None and ax_config is None:
        ax_lr.text(0.99, 0.98, f"Train time: {_format_duration(train_time_seconds)}",
                   transform=ax_lr.transAxes, fontsize=8,
                   ha='right', va='top',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                             edgecolor='#bbbbbb', alpha=0.85))

    # Config panel
    if ax_config is not None:
        ax_config.set_axis_off()
        lines = []
        for k, v in config.items():
            v_clean = _coerce_for_json(v)
            if isinstance(v_clean, float):
                v_str = f'{v_clean:.6g}'
            elif isinstance(v_clean, str) and len(v_clean) > 35:
                v_str = '…' + v_clean[-32:]
            elif isinstance(v_clean, (dict, list)):
                v_str = json.dumps(v_clean, separators=(',', ':'))
                if len(v_str) > 35:
                    v_str = '…' + v_str[-32:]
            else:
                v_str = str(v_clean)
            lines.append(f'{k}: {v_str}')
        if train_time_seconds is not None:
            lines.append('-' * 10)
            lines.append(f'train_time: {_format_duration(train_time_seconds)}')
        max_len = max(len(l) for l in lines) if lines else 1
        lines_padded = [l.ljust(max_len) for l in lines]
        ax_config.text(
            0.5, 1.0, '\n'.join(lines_padded),
            transform=ax_config.transAxes,
            fontsize=7,
            verticalalignment='top',
            horizontalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#f5f5f5',
                      edgecolor='#aaaaaa', alpha=0.9),
        )
        ax_config.set_title('Config', fontsize=9)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.savefig(save_path, bbox_inches='tight', dpi=120)
    plt.close(fig)
    print(f"Training curves → {save_path}")

    # Save loss history as CSV alongside the plot
    csv_path = os.path.splitext(save_path)[0] + '_history.csv'
    n = len(train_loss)
    lr_col = np.asarray(history.get('lr', []), dtype=float)
    if lr_col.size != n:
        lr_col = np.full(n, np.nan)
    with open(csv_path, 'w') as f:
        f.write('epoch,train_loss,val_loss,lr\n')
        for i in range(n):
            f.write(f'{i+1},{train_loss[i]},{val_loss[i]},{lr_col[i]}\n')
    print(f"Loss history   → {csv_path}")


def plot_sobolev_training_curves(
    history,
    save_path,
    train_time_seconds=None,
    title='',
):
    """Plot total / function / derivative loss + LR schedule for Sobolev training.

    Parameters
    ----------
    history : dict
        Per-epoch lists. Required keys: ``train_loss``, ``val_loss``,
        ``train_loss_fn``, ``val_loss_fn``, ``train_loss_deriv``, ``val_loss_deriv``.
        Optional: ``lr``.
    save_path : str
        Full path where the figure will be saved.
    train_time_seconds : float, optional
        Total wall-clock training time — annotated on the total-loss panel.
    title : str
        Figure suptitle.
    """
    train_loss       = np.asarray(history.get('train_loss',       []), dtype=float)
    val_loss         = np.asarray(history.get('val_loss',         []), dtype=float)
    train_loss_fn    = np.asarray(history.get('train_loss_fn',    []), dtype=float)
    val_loss_fn      = np.asarray(history.get('val_loss_fn',      []), dtype=float)
    train_loss_deriv = np.asarray(history.get('train_loss_deriv', []), dtype=float)
    val_loss_deriv   = np.asarray(history.get('val_loss_deriv',   []), dtype=float)
    lr               = np.asarray(history.get('lr',               []), dtype=float)

    if train_loss.size == 0:
        print(f"plot_sobolev_training_curves: history empty — skipping {save_path}")
        return

    epochs = np.arange(1, len(train_loss) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_total, ax_fn, ax_deriv, ax_lr = axes.flatten()

    def _plot_pair(ax, tr, va, ylabel, label_suffix=''):
        ep = np.arange(1, len(tr) + 1)
        ax.plot(ep, tr, label=f'Train{label_suffix}', linewidth=1.5)
        ax.plot(ep, va, label=f'Val{label_suffix}',   linewidth=1.5, linestyle='--')
        if va.size:
            best = int(np.argmin(va))
            ax.scatter(ep[best], va[best], marker='*', s=140, color='goldenrod', zorder=10,
                       label=f'Best: {va[best]:.4f} (ep {ep[best]})')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.legend(loc='best', fontsize=8)
        ax.grid(alpha=0.15)

    _plot_pair(ax_total, train_loss,       val_loss,       'Total loss')
    _plot_pair(ax_fn,    train_loss_fn,    val_loss_fn,    'L_fn')
    _plot_pair(ax_deriv, train_loss_deriv, val_loss_deriv, 'λ·L_deriv')

    ax_total.set_title('Total loss  (L_fn + λ·L_deriv)')
    ax_fn.set_title('Function loss  L_fn')
    ax_deriv.set_title('Derivative loss  λ·L_deriv')

    if train_time_seconds is not None:
        ax_total.text(0.99, 0.98, f"Train time: {_format_duration(train_time_seconds)}",
                      transform=ax_total.transAxes, fontsize=8,
                      ha='right', va='top',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                edgecolor='#bbbbbb', alpha=0.85))

    # LR panel
    if lr.size > 0:
        ax_lr.plot(np.arange(1, len(lr) + 1), lr, marker='o', markersize=3, linewidth=1.4)
        ax_lr.set_yscale('log')
    ax_lr.set_xlabel('Epoch')
    ax_lr.set_ylabel('Learning rate')
    ax_lr.grid(alpha=0.15, which='both')
    ax_lr.set_title('LR schedule')

    if title:
        fig.suptitle(title, fontsize=11)
    fig.savefig(save_path, bbox_inches='tight', dpi=120)
    plt.close(fig)
    print(f"Sobolev training curves → {save_path}")

    # Save CSV with all loss columns
    csv_path = os.path.splitext(save_path)[0] + '_history.csv'
    n = len(train_loss)
    cols = {
        'train_loss':       train_loss,
        'val_loss':         val_loss,
        'train_loss_fn':    train_loss_fn    if train_loss_fn.size    == n else np.full(n, np.nan),
        'val_loss_fn':      val_loss_fn      if val_loss_fn.size      == n else np.full(n, np.nan),
        'train_loss_deriv': train_loss_deriv if train_loss_deriv.size == n else np.full(n, np.nan),
        'val_loss_deriv':   val_loss_deriv   if val_loss_deriv.size   == n else np.full(n, np.nan),
        'lr':               lr               if lr.size               == n else np.full(n, np.nan),
    }
    with open(csv_path, 'w') as f:
        f.write('epoch,' + ','.join(cols.keys()) + '\n')
        for i in range(n):
            vals = ','.join(str(v[i]) for v in cols.values())
            f.write(f'{i+1},{vals}\n')
    print(f"Loss history (Sobolev) → {csv_path}")


def plot_full_sobolev_training_curves(
    history,
    save_path,
    train_time_seconds=None,
    title='',
):
    """Plot total / function / θ-derivative / k-derivative loss + LR schedule
    for combined (θ-Jacobian + k-derivative) Sobolev training.

    Parameters
    ----------
    history : dict
        Per-epoch lists. Required keys: ``train_loss``, ``val_loss``,
        ``train_loss_fn``, ``val_loss_fn``, ``train_loss_theta_deriv``,
        ``val_loss_theta_deriv``, ``train_loss_kderiv``, ``val_loss_kderiv``.
        Optional: ``lr``.
    save_path : str
        Full path where the figure will be saved.
    train_time_seconds : float, optional
        Total wall-clock training time — annotated on the total-loss panel.
    title : str
        Figure suptitle.
    """
    train_loss             = np.asarray(history.get('train_loss',             []), dtype=float)
    val_loss               = np.asarray(history.get('val_loss',               []), dtype=float)
    train_loss_fn          = np.asarray(history.get('train_loss_fn',          []), dtype=float)
    val_loss_fn            = np.asarray(history.get('val_loss_fn',            []), dtype=float)
    train_loss_theta_deriv = np.asarray(history.get('train_loss_theta_deriv', []), dtype=float)
    val_loss_theta_deriv   = np.asarray(history.get('val_loss_theta_deriv',   []), dtype=float)
    train_loss_kderiv      = np.asarray(history.get('train_loss_kderiv',      []), dtype=float)
    val_loss_kderiv        = np.asarray(history.get('val_loss_kderiv',        []), dtype=float)
    lr                     = np.asarray(history.get('lr',                    []), dtype=float)

    if train_loss.size == 0:
        print(f"plot_full_sobolev_training_curves: history empty — skipping {save_path}")
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    ax_total, ax_fn, ax_theta, ax_kderiv, ax_lr, ax_off = axes.flatten()

    def _plot_pair(ax, tr, va, ylabel, label_suffix=''):
        ep = np.arange(1, len(tr) + 1)
        ax.plot(ep, tr, label=f'Train{label_suffix}', linewidth=1.5)
        ax.plot(ep, va, label=f'Val{label_suffix}',   linewidth=1.5, linestyle='--')
        if va.size:
            best = int(np.argmin(va))
            ax.scatter(ep[best], va[best], marker='*', s=140, color='goldenrod', zorder=10,
                       label=f'Best: {va[best]:.4f} (ep {ep[best]})')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.legend(loc='best', fontsize=8)
        ax.grid(alpha=0.15)

    _plot_pair(ax_total,  train_loss,             val_loss,             'Total loss')
    _plot_pair(ax_fn,     train_loss_fn,          val_loss_fn,          'L_fn')
    _plot_pair(ax_theta,  train_loss_theta_deriv, val_loss_theta_deriv, 'λ_θ·L_theta_deriv')
    _plot_pair(ax_kderiv, train_loss_kderiv,      val_loss_kderiv,      'λ_k·L_kderiv')

    ax_total.set_title('Total loss  (L_fn + λ_θ·L_theta_deriv + λ_k·L_kderiv)')
    ax_fn.set_title('Function loss  L_fn')
    ax_theta.set_title('θ-Jacobian derivative loss')
    ax_kderiv.set_title('k-derivative loss')

    if train_time_seconds is not None:
        ax_total.text(0.99, 0.98, f"Train time: {_format_duration(train_time_seconds)}",
                      transform=ax_total.transAxes, fontsize=8,
                      ha='right', va='top',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                edgecolor='#bbbbbb', alpha=0.85))

    # LR panel
    if lr.size > 0:
        ax_lr.plot(np.arange(1, len(lr) + 1), lr, marker='o', markersize=3, linewidth=1.4)
        ax_lr.set_yscale('log')
    ax_lr.set_xlabel('Epoch')
    ax_lr.set_ylabel('Learning rate')
    ax_lr.grid(alpha=0.15, which='both')
    ax_lr.set_title('LR schedule')

    ax_off.axis('off')

    if title:
        fig.suptitle(title, fontsize=11)
    fig.savefig(save_path, bbox_inches='tight', dpi=120)
    plt.close(fig)
    print(f"Full Sobolev training curves → {save_path}")

    # Save CSV with all loss columns
    csv_path = os.path.splitext(save_path)[0] + '_history.csv'
    n = len(train_loss)
    cols = {
        'train_loss':             train_loss,
        'val_loss':               val_loss,
        'train_loss_fn':          train_loss_fn          if train_loss_fn.size          == n else np.full(n, np.nan),
        'val_loss_fn':            val_loss_fn            if val_loss_fn.size            == n else np.full(n, np.nan),
        'train_loss_theta_deriv': train_loss_theta_deriv if train_loss_theta_deriv.size == n else np.full(n, np.nan),
        'val_loss_theta_deriv':   val_loss_theta_deriv   if val_loss_theta_deriv.size   == n else np.full(n, np.nan),
        'train_loss_kderiv':      train_loss_kderiv      if train_loss_kderiv.size      == n else np.full(n, np.nan),
        'val_loss_kderiv':        val_loss_kderiv        if val_loss_kderiv.size        == n else np.full(n, np.nan),
        'lr':                     lr                     if lr.size                     == n else np.full(n, np.nan),
    }
    with open(csv_path, 'w') as f:
        f.write('epoch,' + ','.join(cols.keys()) + '\n')
        for i in range(n):
            vals = ','.join(str(v[i]) for v in cols.values())
            f.write(f'{i+1},{vals}\n')
    print(f"Loss history (Full Sobolev) → {csv_path}")


def compute_deriv_metrics(true_jacs, pred_jacs, param_names):
    """Compute derivative accuracy metrics.

    Parameters
    ----------
    true_jacs : ndarray (N, N_k, n_params)
    pred_jacs : ndarray (N, N_k, n_params)
    param_names : list of str

    Returns
    -------
    dict with keys: r2_per_param, frac_median_per_param, frac_p84_per_param,
                    frac_p98_per_param, frac_per_k_per_param, rmse_per_param
    """
    from sklearn.metrics import r2_score

    eps = 1e-10
    n_params = len(param_names)
    rel_err = (pred_jacs - true_jacs) / (np.abs(true_jacs) + eps)  # (N, N_k, n_params)

    r2_per_param          = np.zeros(n_params)
    frac_median_per_param = np.zeros(n_params)
    frac_p84_per_param    = np.zeros(n_params)
    frac_p95_per_param    = np.zeros(n_params)
    frac_p98_per_param    = np.zeros(n_params)
    frac_max_per_param    = np.zeros(n_params)
    rmse_per_param        = np.zeros(n_params)
    frac_per_k_per_param  = np.zeros((true_jacs.shape[1], n_params))

    for i in range(n_params):
        t_flat = true_jacs[:, :, i].ravel()
        p_flat = pred_jacs[:, :, i].ravel()
        r2_per_param[i]          = r2_score(t_flat, p_flat)
        rmse_per_param[i]        = float(np.sqrt(np.mean((p_flat - t_flat) ** 2)))

        abs_rel = np.abs(rel_err[:, :, i])  # (N, N_k)
        frac_median_per_param[i] = float(np.median(abs_rel))
        frac_p84_per_param[i]    = float(np.percentile(abs_rel, 84))
        frac_p95_per_param[i]    = float(np.percentile(abs_rel, 95))
        frac_p98_per_param[i]    = float(np.percentile(abs_rel, 98))
        frac_max_per_param[i]    = float(np.max(abs_rel))
        frac_per_k_per_param[:, i] = np.median(abs_rel, axis=0)

    return {
        'r2_per_param':           r2_per_param,
        'frac_median_per_param':  frac_median_per_param,
        'frac_p84_per_param':     frac_p84_per_param,
        'frac_p95_per_param':     frac_p95_per_param,
        'frac_p98_per_param':     frac_p98_per_param,
        'frac_max_per_param':     frac_max_per_param,
        'frac_per_k_per_param':   frac_per_k_per_param,
        'rmse_per_param':         rmse_per_param,
    }


def _get_colors(n):
    """n visually distinct colors, cycling the tab10 palette beyond 10 models."""
    return [plt.cm.tab10.colors[i % 10] for i in range(n)]


def plot_deriv_comparison(k, true_jacs, pred_jacs_list, labels, param_names, output=None):
    """2×3 subplot grid: relative error of ∂log10P/∂θ per parameter.

    For each model in pred_jacs_list, shows percentile bands of
    (pred - true) / (|true| + ε) across the evaluation set.

    Parameters
    ----------
    k : ndarray (N_k,)
    true_jacs : ndarray (N, N_k, n_params)
    pred_jacs_list : list of ndarray (N, N_k, n_params)
    labels : list of str
    param_names : list of str  (length 6)
    output : str, optional
    """
    COLORS = _get_colors(len(pred_jacs_list))
    eps = 1e-10
    n_params = len(param_names)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    axes = axes.flatten()

    for i, (ax, name) in enumerate(zip(axes, param_names)):
        for m, (pred_jacs, label, color) in enumerate(zip(pred_jacs_list, labels, COLORS)):
            rel = (pred_jacs[:, :, i] - true_jacs[:, :, i]) / (
                np.abs(true_jacs[:, :, i]) + eps)  # (N, N_k)
            med   = np.median(rel, axis=0)
            p16   = np.percentile(rel, 16, axis=0)
            p84   = np.percentile(rel, 84, axis=0)
            p2    = np.percentile(rel,  2, axis=0)
            p98   = np.percentile(rel, 98, axis=0)

            ax.fill_between(k, p2  * 100, p98 * 100, alpha=0.12, color=color)
            ax.fill_between(k, p16 * 100, p84 * 100, alpha=0.28, color=color)
            ax.semilogx(k, med * 100, '-', lw=1.5, color=color,
                        label=label if i == 0 else None)

        ax.axhline(0, color='k', lw=0.8, ls='--')
        ax.set_xlabel('k [h/Mpc]', fontsize=9)
        ax.set_ylabel(f'Relative error [%]', fontsize=9)
        ax.set_title(f'∂log₁₀P/∂{name}', fontsize=10)
        ax.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
        if i == 0:
            ax.legend(fontsize=8)

    fig.suptitle('Jacobian relative error  (pred − true) / |true|  [median, 1σ, 2σ bands]',
                 fontsize=11)
    if output:
        fig.savefig(output, dpi=150, bbox_inches='tight')
        print(f"Derivative comparison → {output}")
    plt.close(fig)


def plot_jac_summary(deriv_metrics_list, labels, param_names, output=None):
    """Bar chart of Jacobian RMS error per cosmological parameter, one bar per model."""
    COLORS = _get_colors(len(labels))

    n_params = len(param_names)
    n_mod    = len(labels)
    x        = np.arange(n_params)
    width    = 0.8 / n_mod

    fig, ax = plt.subplots(figsize=(9, 5))

    for m, (dm, label, color) in enumerate(zip(deriv_metrics_list, labels, COLORS)):
        vals = dm['rmse_per_param']
        bars = ax.bar(x + m * width - 0.4 + width / 2, vals, width,
                      label=label, color=color, alpha=0.8)
        for bar, v in zip(bars, vals):
            fmt = f'{v:.2e}' if v < 0.001 else f'{v:.4f}'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    fmt, ha='center', va='bottom', fontsize=6.5, rotation=90)

    if n_mod == 2:
        all_vals = np.concatenate([dm['rmse_per_param'] for dm in deriv_metrics_list])
        y_max = float(np.max(all_vals[np.isfinite(all_vals) & (all_vals > 0)])) if np.any(all_vals > 0) else 1.0
        ax.set_ylim(0, y_max * 1.65)
        for pi in range(n_params):
            v0 = deriv_metrics_list[0]['rmse_per_param'][pi]
            v1 = deriv_metrics_list[1]['rmse_per_param'][pi]
            if abs(v1) < 1e-30:
                continue
            ratio  = v0 / v1
            x0     = x[pi] + 0 * width - 0.4 + width / 2
            x1     = x[pi] + 1 * width - 0.4 + width / 2
            x_mid  = (x0 + x1) / 2
            offset = max(max(v0, v1) * 0.12, y_max * 0.025)
            y_line = max(v0, v1) + offset
            ax.plot([x0, x0], [v0, y_line], color='k', lw=0.8)
            ax.plot([x1, x1], [v1, y_line], color='k', lw=0.8)
            ax.plot([x0, x1], [y_line, y_line], color='k', lw=0.8)
            fmt_r = f'{ratio:.2g}×'
            ax.text(x_mid, y_line + y_max * 0.01, fmt_r,
                    ha='center', va='bottom', fontsize=7, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(param_names, rotation=15, ha='right')
    ax.set_ylabel('RMSE of Jacobian')
    ax.set_title('Jacobian RMS error per parameter')
    ax.legend(fontsize=8)
    ax.grid(axis='y', ls='--', lw=0.5)
    plt.tight_layout()

    if output:
        fig.savefig(output, dpi=150, bbox_inches='tight')
        print(f"Saved → {output}")
    plt.close(fig)


def plot_pk_rms(k, log_truth, log_preds_list, labels, output=None, n_show=200):
    """3-panel P(k) plot: spectra (top), normalised RMS error (middle), ratio (bottom).

    The ratio panel is only shown when there are ≥2 models; it plots
    rms_model0(k) / rms_model_i(k) on a linear axis, with the mean ratio
    over k shown in the legend.
    """
    from matplotlib.lines import Line2D
    COLORS = _get_colors(len(log_preds_list))

    rng = np.random.default_rng(0)
    N   = len(log_truth)
    idx = rng.choice(N, size=min(n_show, N), replace=False)

    show_ratio   = len(log_preds_list) >= 2
    height_ratios = [3, 1, 1] if show_ratio else [3, 1]
    fig, axes = plt.subplots(
        len(height_ratios), 1,
        figsize=(9, 8 if show_ratio else 7),
        gridspec_kw={'height_ratios': height_ratios},
        sharex=True)
    fig.subplots_adjust(hspace=0.05)
    ax_top, ax_bot = axes[0], axes[1]
    ax_rat = axes[2] if show_ratio else None

    # Top: spectra
    ax_top.plot(k, log_truth[idx].T, color='gray', lw=0.5, alpha=0.25)
    for pred, color in zip(log_preds_list, COLORS):
        ax_top.plot(k, pred[idx].T, color=color, lw=0.5, alpha=0.25, ls='--')
    handles = [Line2D([0], [0], color='gray', lw=1.5, label='truth')]
    for label, color in zip(labels, COLORS):
        handles.append(Line2D([0], [0], color=color, lw=1.5, ls='--', label=label))
    ax_top.legend(handles=handles, fontsize=8)
    ax_top.set_xscale('log')
    ax_top.set_ylabel(r'$\log_{10} P(k)$')
    ax_top.set_title(r'$\log_{10} P(k)$  —  emulator vs truth')
    ax_top.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # Middle: normalised rms error per k-mode
    rms_k = np.sqrt(np.mean(log_truth ** 2, axis=0))  # (N_k,)
    err_k_list = []
    for pred, label, color in zip(log_preds_list, labels, COLORS):
        err_k = np.sqrt(np.mean((pred - log_truth) ** 2, axis=0))
        err_k_list.append(err_k)
        ax_bot.plot(k, err_k / rms_k, color=color, lw=1.5, label=label)
    ax_bot.set_xscale('log')
    ax_bot.set_yscale('log')
    ax_bot.set_ylabel(r'$\mathrm{rms}\,\Delta(k)\,/\,\mathrm{rms}\,P(k)$')
    ax_bot.legend(fontsize=8)
    ax_bot.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)

    if show_ratio:
        plt.setp(ax_bot.get_xticklabels(), visible=False)
        ref_err = err_k_list[0]
        for i in range(1, len(log_preds_list)):
            ratio      = ref_err / err_k_list[i]
            mean_ratio = np.mean(ratio)
            ax_rat.plot(k, ratio, color=COLORS[i], lw=1.5,
                        label=f'{labels[0]} / {labels[i]}: {mean_ratio:.1f}×')
        ax_rat.axhline(1, color='gray', lw=1, ls='--')
        ax_rat.set_xscale('log')
        ax_rat.set_xlabel('k [h/Mpc]')
        ax_rat.set_ylabel('ratio')
        ax_rat.legend(fontsize=8)
        ax_rat.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
    else:
        ax_bot.set_xlabel('k [h/Mpc]')

    if output:
        fig.savefig(output, dpi=150, bbox_inches='tight')
        print(f"RMS error P(k) plot → {output}")
    plt.close(fig)


def plot_jac_rms(k, true_jacs, pred_jacs_list, labels, param_names,
                 output=None, n_show=200):
    """2x3 grid of Jacobian panels: curves (top), normalised RMS error (middle),
    and ratio panel (bottom, only when ≥2 models).

    The ratio panel plots rms_model0(k) / rms_model_i(k) on a linear axis,
    with the mean ratio over k shown in the legend.
    """
    from matplotlib.lines import Line2D
    COLORS = _get_colors(len(pred_jacs_list))

    rng = np.random.default_rng(0)
    N   = true_jacs.shape[0]
    idx = rng.choice(N, size=min(n_show, N), replace=False)

    show_ratio    = len(pred_jacs_list) >= 2
    inner_ratios  = [3, 1, 1] if show_ratio else [3, 1]
    fig_height    = 12 if show_ratio else 9

    fig = plt.figure(figsize=(18, fig_height))
    gs_outer = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)

    for pi, name in enumerate(param_names):
        row_o, col_o = pi // 3, pi % 3
        gs_inner = gs_outer[row_o, col_o].subgridspec(
            len(inner_ratios), 1, height_ratios=inner_ratios, hspace=0.08)
        ax_top = fig.add_subplot(gs_inner[0])
        ax_bot = fig.add_subplot(gs_inner[1], sharex=ax_top)
        ax_rat = fig.add_subplot(gs_inner[2], sharex=ax_top) if show_ratio else None

        # Top: Jacobian curves
        ax_top.plot(k, true_jacs[idx, :, pi].T,
                    color='gray', lw=0.5, alpha=0.25)
        for pred_jacs, color in zip(pred_jacs_list, COLORS):
            ax_top.plot(k, pred_jacs[idx, :, pi].T,
                        color=color, lw=0.5, alpha=0.25, ls='--')
        ax_top.set_xscale('log')
        ax_top.set_ylabel(f'dlogP/d({name})', fontsize=7)
        ax_top.set_title(name, fontsize=9)
        ax_top.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        # Legend in first panel only
        if pi == 0:
            handles = [Line2D([0], [0], color='gray', lw=1.5, label='truth')]
            for label, color in zip(labels, COLORS):
                handles.append(Line2D([0], [0], color=color, lw=1.5,
                                      ls='--', label=label))
            ax_top.legend(handles=handles, fontsize=7)

        # Middle: normalised rms error per k-mode
        rms_k = np.sqrt(np.mean(true_jacs[:, :, pi] ** 2, axis=0))  # (N_k,)
        err_k_list = []
        for pred_jacs, label, color in zip(pred_jacs_list, labels, COLORS):
            err_k = np.sqrt(
                np.mean((pred_jacs[:, :, pi] - true_jacs[:, :, pi]) ** 2, axis=0))
            err_k_list.append(err_k)
            ax_bot.plot(k, err_k / rms_k, color=color, lw=1.5, label=label)
        ax_bot.set_xscale('log')
        ax_bot.set_yscale('log')
        ax_bot.set_ylabel(r'$\mathrm{rms}\,\Delta(k)\,/\,\mathrm{rms}\,J(k)$', fontsize=7)
        ax_bot.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)

        # Bottom: ratio panel
        if show_ratio:
            plt.setp(ax_bot.get_xticklabels(), visible=False)
            ref_err = err_k_list[0]
            for i in range(1, len(pred_jacs_list)):
                ratio      = ref_err / err_k_list[i]
                mean_ratio = np.mean(ratio)
                ax_rat.plot(k, ratio, color=COLORS[i], lw=1.5,
                            label=f'{labels[0]}/{labels[i]}: {mean_ratio:.1f}×')
            ax_rat.axhline(1, color='gray', lw=1, ls='--')
            ax_rat.set_xscale('log')
            ax_rat.set_xlabel('k [h/Mpc]', fontsize=8)
            ax_rat.set_ylabel('ratio', fontsize=7)
            ax_rat.legend(fontsize=6)
            ax_rat.grid(True, which='both', ls='--', lw=0.4, alpha=0.5)
        else:
            ax_bot.set_xlabel('k [h/Mpc]', fontsize=8)

    fig.suptitle(
        r'$\partial\log_{10}P(k)/\partial\theta$  —  normalised RMS error',
        fontsize=11)

    if output:
        fig.savefig(output, dpi=150, bbox_inches='tight')
        print(f"RMS error Jacobian plot → {output}")
    plt.close(fig)


def plot_lhs_samples(samples, param_names=None, output=None):
    """2D scatter matrix of LHS parameter samples (notebook cell 6–7 style)."""
    if param_names is None:
        param_names = COSMO_PARAM_NAMES
    pairs = list(itertools.combinations(range(samples.shape[1]), 2))
    n_cols = 3
    n_rows = int(np.ceil(len(pairs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = axes.flatten()
    for idx, (d1, d2) in enumerate(pairs):
        axes[idx].scatter(samples[:, d1], samples[:, d2], s=5, alpha=0.5)
        axes[idx].set_xlabel(param_names[d1])
        axes[idx].set_ylabel(param_names[d2])
        axes[idx].grid(True, lw=0.4)
    for j in range(len(pairs), len(axes)):
        axes[j].axis('off')
    fig.suptitle(f'LHS parameter samples  (n={len(samples)})')
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
