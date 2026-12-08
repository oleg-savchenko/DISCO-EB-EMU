#!/usr/bin/env python3
"""
Generate a P(k) training set as fast as the solver allows (no gradients).

    python generate_spectra.py --num-samples 10000 --output spectra_10k.npz

Same physics, numerics and output format as training_data/generate_training_data.py; see
datagen.py for the pipeline and README.md for the measured speed-up.
"""
import datagen

if __name__ == "__main__":
    args = datagen.build_parser(__doc__, "./spectra_10k.npz").parse_args()
    datagen.run(args, with_jacobians=False)
