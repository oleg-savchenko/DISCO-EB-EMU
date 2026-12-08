#!/usr/bin/env python3
"""
Generate P(k) AND dlog10P/dtheta (all 6 parameters) in ONE forward pass.

    python generate_spectra_jacobians.py --num-samples 10000 --output spectra_jac_10k.npz
    # same cosmologies as an existing spectra file:
    python generate_spectra_jacobians.py --params-from spectra_10k.npz --output spectra_jac_10k.npz

The spectra are the same as generate_spectra.py's for the same cosmologies (the primal is
untouched by the tangent machinery), so this replaces a spectra run + a Jacobian run.
"""
import datagen

if __name__ == "__main__":
    args = datagen.build_parser(__doc__, "./spectra_jac_10k.npz").parse_args()
    datagen.run(args, with_jacobians=True)
