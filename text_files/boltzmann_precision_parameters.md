# Boltzmann Solver Precision Parameters

## Multipole truncation (lmaxg, lmaxgp, lmaxr, lmaxnu)

The Boltzmann hierarchy for each species is an infinite tower of coupled ODEs for multipole moments F_ℓ(k, τ). You truncate it at some ℓ_max and apply a closure relation. Higher ℓ_max = more accurate angular structure of the distribution function, especially important at small scales (large k) where free-streaming creates power at high multipoles. The four parameters control the truncation for: photons (g), polarized photons (gp), massless neutrinos/relativistic species (r), and massive neutrinos (nu).

## Neutrino momentum bins (nqmax)

Massive neutrinos are not a single fluid — you need to integrate over their Fermi-Dirac momentum distribution. nqmax is the number of discrete momentum bins used for that integral. More bins = better sampling of the distribution, especially important for the neutrino free-streaming scale and the suppression of P(k) at high k.

## ODE tolerances (rtol, atol)

Standard adaptive step-size integrator tolerances: relative and absolute error targets per step. Tighter tolerances → smaller steps → more accurate but slower integration of the perturbation ODEs.

## max_steps

Hard cap on the number of ODE integration steps. At lmax=31 the system is much larger so needs far more steps to integrate from a~10⁻⁵ to today; 2048 is tight for production but enough at lmax=11 where the system is smaller.

## k_per_decade_for_pk / k_per_decade_for_bao (CLASS-specific)

How densely to sample k-modes when building the output P(k) grid. The BAO setting is higher because BAO wiggles require finer k resolution to resolve accurately. These don't affect the accuracy of each individual mode — only the density of the output grid.

## Reference: settings comparison

| Setting | CLASS default | Notebook CLASS | Emulator DISCO-EB |
|---------|--------------|----------------|-------------------|
| l_max_g | 12 | 31 | 11 |
| l_max_pol_g | 10 | 31 | 11 |
| l_max_ur | 17 | 31 | 11 |
| l_max_ncdm | 17 | 31 | 11 |
| k_per_decade_for_pk | 10 | 100 | — |
| k_per_decade_for_bao | 70 | 100 | — |

The notebook (`nb_discoeb_class_comparison.ipynb`) ran CLASS at significantly above-default precision for a paper-quality convergence test. DISCO-EB at lmax=11 is comparable to default CLASS precision.

## What settings do other emulators use?

Based on the literature (verify against original papers):

**CosmoPower** (Spurio Mancini et al. 2022) — uses CLASS and CAMB at roughly default precision for their training sets. The philosophy is that the emulator reproduces whatever the solver outputs, so using default settings means the emulator is a fast replacement for default CLASS/CAMB, which is what most downstream users run anyway.

**CONNECT** (Nygaard et al. 2022/2023) — also uses CLASS at close to default settings, with some modest increases for CMB spectra accuracy. Their focus is on matching what practitioners actually use.

**EuclidEmulator2** (Knabenhans et al. 2021) — uses CLASS at somewhat elevated precision since it targets sub-percent accuracy for weak lensing forecasts, but still not as extreme as the comparison notebook.

**General pattern:** emulator papers use CLASS at default or mildly enhanced settings, for two reasons:
1. The emulator is meant to replace *default* CLASS in MCMC pipelines — matching a high-precision CLASS that nobody actually runs in production doesn't add value
2. Training data generation is expensive; default settings are fast enough to produce 10k–100k samples

**Implication for DISCO-EB emulator:** DISCO-EB at lmax=11, nqmax=3 is in line with what other emulators use as their training data source. The real question is whether it is accurate enough relative to high-precision CLASS — which is what `test_perturbations.py` and the comparison notebook address.
