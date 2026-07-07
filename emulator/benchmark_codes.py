#!/usr/bin/env python3
"""
benchmark_codes.py — Compare runtimes of CLASS, DISCO-EB, and the emulator.

All codes are run on a single fiducial cosmology with 420 k-modes at z=0.
JAX codes (DISCO-EB, emulator) are timed twice: the first call includes JIT
compilation; the second is the warm/steady-state runtime.
CLASS has no JIT; it is run twice to show consistency.

Usage (from repo root):
    # Interactive (requires eb venv):
    source /gpfs/home5/osavchenko/venvs/eb/bin/activate
    python3 emulator/benchmark_codes.py

    # GPU node:
    sbatch emulator/gpu_job_benchmark_codes.sh
"""

import argparse
import csv
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

EMULATOR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EMULATOR_DIR)


# ── Fiducial cosmology ─────────────────────────────────────────────────────────
# Planck-like values; same parameter order as the emulator training data.

FIDUCIAL = np.array([
    0.02237,   # omega_b  = Omega_b * h^2
    0.1200,    # omega_cdm = Omega_cdm * h^2
    0.6774,    # h
    0.9652,    # n_s
    3.044,     # ln(10^10 A_s)  — natural log, as used by DISCO-EB
    0.0,       # z
], dtype=np.float64)

# Derived quantities for CLASS
_h      = float(FIDUCIAL[2])
_Omegab = float(FIDUCIAL[0]) / _h**2
_Omegam = float(FIDUCIAL[0] + FIDUCIAL[1]) / _h**2
_A_s    = float(np.exp(FIDUCIAL[4]) * 1e-10)   # A_s in CLASS units
_n_s    = float(FIDUCIAL[3])
_Neff   = 3.046
_Tnu    = (4.0 / 11.0) ** (1.0 / 3.0)
# N_ur = relativistic neutrino species after removing the 1 massive one
_N_ur   = _Neff - 1.0 * (_Tnu / _Tnu) ** 4    # = Neff - 1 = 2.046

# k-grid: 420 log-spaced points in h/Mpc, identical to training data
K_MODES_NP  = np.logspace(np.log10(1e-5), np.log10(10.0), 420)
K_MODES_JAX = jnp.asarray(K_MODES_NP)
FIDUCIAL_JAX = jnp.asarray(FIDUCIAL)


# ── Timing helper ─────────────────────────────────────────────────────────────

def _time_twice(thunk, label):
    """
    Call thunk() twice and return (compile_s, warm_s).
    thunk() must call .block_until_ready() on any JAX outputs before returning.
    """
    print(f"  {label} [compile] ...", end=" ", flush=True)
    t0 = time.perf_counter()
    thunk()
    compile_s = time.perf_counter() - t0
    print(f"{compile_s:.2f}s")

    print(f"  {label} [warm]    ...", end=" ", flush=True)
    t0 = time.perf_counter()
    thunk()
    warm_s = time.perf_counter() - t0
    print(f"{warm_s:.4f}s")

    return compile_s, warm_s


def _time_once(thunk, label):
    """Call thunk() once (for CLASS). Returns elapsed seconds."""
    print(f"  {label}  ...", end=" ", flush=True)
    t0 = time.perf_counter()
    thunk()
    elapsed = time.perf_counter() - t0
    print(f"{elapsed:.2f}s")
    return elapsed


# ── 1. CLASS ──────────────────────────────────────────────────────────────────

def bench_class(precision, skip):
    if skip:
        return None, None
    try:
        from classy import Class
    except ImportError:
        print("  classy not installed — skipping CLASS benchmarks")
        return None, None

    # Base params cover a quick z=0 run on our training k-grid.
    # Dark energy fluid is always enabled to match w0=-0.99 used by DISCO-EB.
    base_params = {
        'Omega_b':              _Omegab,
        'Omega_cdm':            _Omegam - _Omegab,
        'h':                    _h,
        'A_s':                  _A_s,
        'n_s':                  _n_s,
        'T_cmb':                2.7255,
        'YHe':                  0.248,
        'N_ur':                 _N_ur,
        'N_ncdm':               1,
        'm_ncdm':               0.06,
        'T_ncdm':               _Tnu,
        'gauge':                'synchronous',
        'reio_parametrization': 'reio_none',
        'output':               'mPk',
        'P_k_max_1/Mpc':        10.0 * _h * 1.01,  # covers our 10 h/Mpc k-grid
        'z_max_pk':             0.0,
        # Dark energy fluid: w0=-0.99 to match DISCO-EB fiducial
        'Omega_Lambda':         0.0,
        'w0_fld':               -0.99,
        'wa_fld':               0.0,
        'cs2_fld':              1.0,
        'use_ppf':              'no',
        # No explicit tol_perturbations_integration: use CLASS default (~1e-6)
    }
    # High-precision params: l_max=31 matches DISCO-EB high lmaxg=31.
    # k_per_decade=100 is CLASS-specific (DISCO-EB evaluates directly at each k-mode).
    high_params = {
        'k_per_decade_for_pk':  100,
        'k_per_decade_for_bao': 100,
        'l_max_g':              31,
        'l_max_pol_g':          31,
        'l_max_ur':             31,
        'l_max_ncdm':           31,
    }

    results = {}
    for prec in (['default'] if precision == 'default' else ['default', 'high']):
        params = {**base_params, **(high_params if prec == 'high' else {})}

        def _run_class():
            cosmo = Class()
            cosmo.set(params)
            cosmo.compute()
            # Extract P(k) at our k-grid
            _ = np.array([cosmo.pk_lin(ki * _h, 0.0) * _h**3 for ki in K_MODES_NP])
            cosmo.struct_cleanup()

        t1 = _time_once(_run_class, f"CLASS ({prec} precision) run 1")
        t2 = _time_once(_run_class, f"CLASS ({prec} precision) run 2")
        results[prec] = (t1, t2)

    return results.get('default'), results.get('high')


# ── 2. DISCO-EB P(k) ──────────────────────────────────────────────────────────

def _make_discoeb_pk_impl(lmaxg, lmaxgp, lmaxr, lmaxnu, nqmax, max_steps, rtol, atol):
    """Return the raw (un-JIT'd) P(k) function for a given precision setting."""
    from discoeb.background import evolve_background
    from discoeb.perturbations import evolve_perturbations, get_power

    def _impl(cosmo_params, kmodes_in_Mpc_h):
        ob_h2, omc_h2, h, ns, lnAs, z = cosmo_params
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
            'Neff':    3.046 - N_nu_mass * (Tnu / Tnu) ** 4,
            'Nmnu':    N_nu_mass,
            'mnu':     0.06,
            'k_p':     0.05,
        }
        param_bg = evolve_background(param=param, thermo_module='RECFAST')
        y, kmodes, param_bg = evolve_perturbations(
            param=param_bg, kmodes=h * kmodes_in_Mpc_h,
            aexp_out=jnp.array([1.0 / (1.0 + z)]),
            lmaxg=lmaxg, lmaxgp=lmaxgp, lmaxr=lmaxr, lmaxnu=lmaxnu,
            nqmax=nqmax, max_steps=max_steps, rtol=rtol, atol=atol,
        )
        Pk = get_power(k=kmodes, y=y[:, 0, :], idx=4, param=param_bg)
        return Pk * h**3

    return _impl


def _make_discoeb_pk_fn(lmaxg, lmaxgp, lmaxr, lmaxnu, nqmax, max_steps, rtol, atol):
    """Return a JIT-compiled P(k) function."""
    return jax.jit(_make_discoeb_pk_impl(
        lmaxg, lmaxgp, lmaxr, lmaxnu, nqmax, max_steps, rtol, atol))


PREC_SETTINGS = {
    'default': dict(lmaxg=11, lmaxgp=11, lmaxr=11, lmaxnu=11,
                    nqmax=3, max_steps=32768, rtol=1e-6, atol=1e-6),
    'high':    dict(lmaxg=31, lmaxgp=31, lmaxr=31, lmaxnu=31,
                    nqmax=5, max_steps=32768, rtol=1e-6, atol=1e-6),
}


def bench_discoeb_pk(precision, skip_high):
    results = {}
    precisions = ['default'] if skip_high else ['default', 'high']
    for prec in precisions:
        fn = _make_discoeb_pk_fn(**PREC_SETTINGS[prec])

        def _run(fn=fn):
            Pk = fn(FIDUCIAL_JAX, K_MODES_JAX)
            Pk.block_until_ready()

        compile_s, warm_s = _time_twice(_run, f"DISCO-EB P(k) {prec}")
        results[prec] = (compile_s, warm_s)
    return results.get('default'), results.get('high')


# ── 3. DISCO-EB Jacobians ─────────────────────────────────────────────────────

def bench_discoeb_jac(skip_high):
    results = {}
    precisions = ['default'] if skip_high else ['default', 'high']
    for prec in precisions:
        impl = _make_discoeb_pk_impl(**PREC_SETTINGS[prec])

        def _log_pk(cosmo_params, kmodes_in_Mpc_h, impl=impl):
            return jnp.log10(impl(cosmo_params, kmodes_in_Mpc_h) + 1e-30)

        jac_fn = jax.jit(jax.jacfwd(_log_pk, argnums=0))

        def _run(jac_fn=jac_fn):
            J = jac_fn(FIDUCIAL_JAX, K_MODES_JAX)
            J.block_until_ready()

        compile_s, warm_s = _time_twice(_run, f"DISCO-EB Jacobians ({prec} prec)")
        results[prec] = (compile_s, warm_s)
    return results.get('default'), results.get('high')


# ── 4 & 5. Emulator ───────────────────────────────────────────────────────────

def bench_emulator(model):
    fwd = model['_forward']
    w,  h  = model['weights'],    model['h_params']
    pm, ps = model['param_mean'], model['param_std']
    fm, fs = model['feat_mean'],  model['feat_std']

    # Shape (1, 6): single cosmology as a batch of size 1
    params_batch = FIDUCIAL_JAX[None, :]

    # P(k) forward pass
    _jit_pk = jax.jit(jax.vmap(lambda x: fwd(w, h, pm, ps, fm, fs, x)))

    def _run_pk():
        out = _jit_pk(params_batch)
        out.block_until_ready()

    pk_times = _time_twice(_run_pk, "Emulator P(k)")

    # Jacobians via jacfwd through the network
    _jit_jac = jax.jit(jax.vmap(jax.jacfwd(lambda x: fwd(w, h, pm, ps, fm, fs, x))))

    def _run_jac():
        J = _jit_jac(params_batch)
        J.block_until_ready()

    jac_times = _time_twice(_run_jac, "Emulator Jacobians")

    return pk_times, jac_times


# ── Output table ───────────────────────────────────────────────────────────────

def _fmt(seconds):
    if seconds is None:
        return "        N/A"
    if seconds < 1e-3:
        return f"{seconds * 1e6:8.1f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:8.2f} ms"
    return f"{seconds:8.2f}  s"


def print_table(results):
    W = 56
    print()
    print("=" * W)
    print("  Runtime comparison — single cosmology, 420 k-modes, z=0")
    print("=" * W)
    rows = [
        ("CLASS (default) run 1",            results.get('class_default_r1')),
        ("CLASS (default) run 2",            results.get('class_default_r2')),
        ("CLASS (high)    run 1",            results.get('class_high_r1')),
        ("CLASS (high)    run 2",            results.get('class_high_r2')),
        (None, None),
        ("DISCO-EB P(k) default  [compile]", results.get('discoeb_default_compile')),
        ("DISCO-EB P(k) default  [warm]",    results.get('discoeb_default_warm')),
        ("DISCO-EB P(k) high     [compile]", results.get('discoeb_high_compile')),
        ("DISCO-EB P(k) high     [warm]",    results.get('discoeb_high_warm')),
        ("DISCO-EB Jac default   [compile]", results.get('discoeb_jac_default_compile')),
        ("DISCO-EB Jac default   [warm]",    results.get('discoeb_jac_default_warm')),
        ("DISCO-EB Jac high      [compile]", results.get('discoeb_jac_high_compile')),
        ("DISCO-EB Jac high      [warm]",    results.get('discoeb_jac_high_warm')),
        (None, None),
        ("Emulator P(k)          [compile]", results.get('emu_pk_compile')),
        ("Emulator P(k)          [warm]",    results.get('emu_pk_warm')),
        ("Emulator Jacobians     [compile]", results.get('emu_jac_compile')),
        ("Emulator Jacobians     [warm]",    results.get('emu_jac_warm')),
    ]
    for label, val in rows:
        if label is None:
            print()
        else:
            print(f"  {label:<38} {_fmt(val)}")
    print()
    print("=" * W)

    # Speedup ratios
    pairs = [
        ("DISCO-EB default warm / Emulator P(k) warm",
         'discoeb_default_warm', 'emu_pk_warm'),
        ("DISCO-EB Jac default warm / Emulator Jac warm",
         'discoeb_jac_default_warm', 'emu_jac_warm'),
    ]
    for label, k_slow, k_fast in pairs:
        slow = results.get(k_slow)
        fast = results.get(k_fast)
        if slow and fast and fast > 0:
            print(f"  Speedup {label}:  {slow/fast:.0f}×")
    print("=" * W)
    print()


def save_csv(results, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = [
        ('class_default_r1',         results.get('class_default_r1')),
        ('class_default_r2',         results.get('class_default_r2')),
        ('class_high_r1',            results.get('class_high_r1')),
        ('class_high_r2',            results.get('class_high_r2')),
        ('discoeb_default_compile',  results.get('discoeb_default_compile')),
        ('discoeb_default_warm',     results.get('discoeb_default_warm')),
        ('discoeb_high_compile',     results.get('discoeb_high_compile')),
        ('discoeb_high_warm',        results.get('discoeb_high_warm')),
        ('discoeb_jac_default_compile', results.get('discoeb_jac_default_compile')),
        ('discoeb_jac_default_warm',   results.get('discoeb_jac_default_warm')),
        ('discoeb_jac_high_compile',   results.get('discoeb_jac_high_compile')),
        ('discoeb_jac_high_warm',      results.get('discoeb_jac_high_warm')),
        ('emu_pk_compile',           results.get('emu_pk_compile')),
        ('emu_pk_warm',              results.get('emu_pk_warm')),
        ('emu_jac_compile',          results.get('emu_jac_compile')),
        ('emu_jac_warm',             results.get('emu_jac_warm')),
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['benchmark', 'time_s'])
        for name, val in rows:
            writer.writerow([name, '' if val is None else f'{val:.6f}'])
    print(f"CSV saved → {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Time CLASS, DISCO-EB, and the emulator on a single cosmology.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--model', default='./emulator/runs/model_discoeb.pkl',
                   help='Emulator pkl file')
    p.add_argument('--output', default=None, metavar='CSV',
                   help='Save timing results to this CSV path')
    p.add_argument('--no-class',  dest='run_class', action='store_false',
                   help='Skip CLASS benchmarks')
    p.add_argument('--no-high',   dest='run_high',  action='store_false',
                   help='Skip high-precision DISCO-EB and CLASS runs')
    p.set_defaults(run_class=True, run_high=True)
    return p


def main():
    args = build_parser().parse_args()
    results = {}

    # CLASS
    print("\n=== CLASS ===")
    default_times, high_times = bench_class(
        precision='high' if args.run_high else 'default',
        skip=not args.run_class,
    )
    if default_times:
        results['class_default_r1'], results['class_default_r2'] = default_times
    if high_times:
        results['class_high_r1'], results['class_high_r2'] = high_times

    # DISCO-EB P(k)
    print("\n=== DISCO-EB P(k) ===")
    default_pk, high_pk = bench_discoeb_pk(
        precision='high' if args.run_high else 'default',
        skip_high=not args.run_high,
    )
    if default_pk:
        results['discoeb_default_compile'], results['discoeb_default_warm'] = default_pk
    if high_pk:
        results['discoeb_high_compile'], results['discoeb_high_warm'] = high_pk

    # DISCO-EB Jacobians
    print("\n=== DISCO-EB Jacobians ===")
    default_jac, high_jac = bench_discoeb_jac(skip_high=not args.run_high)
    if default_jac:
        results['discoeb_jac_default_compile'], results['discoeb_jac_default_warm'] = default_jac
    if high_jac:
        results['discoeb_jac_high_compile'], results['discoeb_jac_high_warm'] = high_jac

    # Emulator
    print("\n=== Emulator ===")
    from evaluate_sobolev import load_model
    model = load_model(args.model)
    print(f"  Loaded: {args.model}  (format: {model['format']})")
    pk_times, jac_times = bench_emulator(model)
    results['emu_pk_compile'],  results['emu_pk_warm']  = pk_times
    results['emu_jac_compile'], results['emu_jac_warm'] = jac_times

    # Print summary table
    print_table(results)

    if args.output:
        save_csv(results, args.output)


if __name__ == '__main__':
    main()
