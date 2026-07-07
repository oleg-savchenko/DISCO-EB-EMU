#!/usr/bin/env python3
"""
emulator/run_jax_nn.py — Launcher for emulator/jax_nn.py.

Mirrors the default hyperparameters of emulator/train.py so results
can be compared directly.
"""

import argparse
import os
import sys
import time

import numpy as np

# jax_nn.py and utils.py are not packages — add their directory to the path
sys.path.insert(0, os.path.dirname(__file__))
import jax_nn
from utils import plot_training_curves


def build_parser():
    p = argparse.ArgumentParser(
        description="Train jax_nn.py emulator on DISCO-EB training data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data",
                   default="./emulator/training_data/training_data_10k.npz")
    p.add_argument("--output",
                   default="./emulator/runs/model_jax_nn")
    p.add_argument("--n-hidden",      type=int,   nargs="+", default=[512, 512, 512])
    p.add_argument("--learning-rates", type=float, nargs="+",
                   default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    p.add_argument("--batch-sizes",   type=int,   nargs="+",
                   default=[1024, 1024, 1024, 1024, 1024])
    p.add_argument("--max-epochs",    type=int,   nargs="+",
                   default=[1000, 1000, 1000, 1000, 1000])
    p.add_argument("--patience",      type=int,   nargs="+",
                   default=[100,  100,  100,  100,  100])
    p.add_argument("--val-split",     type=float, default=0.1)
    p.add_argument("--seed",          type=int,   default=5)
    return p


def main():
    args = build_parser().parse_args()

    lengths = {
        "--learning-rates": len(args.learning_rates),
        "--batch-sizes":    len(args.batch_sizes),
        "--max-epochs":     len(args.max_epochs),
        "--patience":       len(args.patience),
    }
    if len(set(lengths.values())) != 1:
        raise SystemExit(f"Per-stage lists must have equal length. Got: {lengths}")

    print(f"Loading {args.data} ...", flush=True)
    d = np.load(args.data)
    params_np  = d["cosmo_params_samples"]
    spectra_np = d["power_spectra"]
    k_modes    = d["k_modes"]
    print(f"  {params_np.shape[0]} cosmologies x {k_modes.shape[0]} k-modes")

    from jax import random
    seed = random.PRNGKey(args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    t0 = time.time()
    _, _, history = jax_nn.TrainModelInBatches(
        training_parameters=params_np,
        training_features=spectra_np,
        filename_saved_model=args.output,
        n_hidden=args.n_hidden,
        modes=k_modes,
        validation_split=args.val_split,
        learning_rates=args.learning_rates,
        batch_sizes=args.batch_sizes,
        patience_values=args.patience,
        max_epochs=args.max_epochs,
        seed=seed,
    )
    train_time = time.time() - t0
    print(f"\nTotal training time: {train_time:.1f}s", flush=True)
    print(f"Model saved -> {args.output}.pkl")

    stem = os.path.splitext(os.path.abspath(args.output))[0]
    plot_training_curves(
        history,
        save_path=stem + '_training_curves.png',
        config=vars(args),
        train_time_seconds=train_time,
        title=f'jax_nn.py — {os.path.basename(stem)}',
    )


if __name__ == "__main__":
    main()
