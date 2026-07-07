# DISCO-EB - The DISCO-DJ Einstein-Boltzmann module
Implementation of a differentiable linear Einstein-Boltzmann solver for cosmology in JAX -- a module of the DISCO-DJ framework (DIfferentiable Simulations for COsmology, Done with Jax).

Note that this program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY.

Currently supported features (the list is growing, so check back):

- Autodifferentiable via JAX
- Standard LCDM model with Quintessence DE fluid (w0,wa) and massive neutrinos (one species)
- Thermal history solver based on a simplified Recfast implementation in the module
- Numerous example jupyter notebooks, e.g. for Euclid-like Fisher forecasts
  
New modules/plugins can be easily added (see how to contribute in CONTRIBUTING.md file). We are enthusiastic if extensions/improvements that are of broader interest are re-integrated into the master branch and DISCO-EB grows as a community effort.

Currently work in progress:

- performance improvements

## Installation

### Simple Install

```bash
pip install git+https://github.com/ohahn/DISCO-EB.git
```
### For Development

In a fresh virtual environment:

```bash
git clone https://github.com/ohahn/DISCO-EB.git
cd DISCO-EB
pip install -e .
```

#### Running the tests

First install the additional dependencies with the `[dev]` flag:

```bash
cd DISCO-EB
pip install -e '.[dev]'
```

Then run `pytest` to start the tests. This should be run on GPU platforms.


## Getting started

Start with the sample notebook [nb_minimal_example.ipynb](https://github.com/ohahn/DISCO-EB/blob/master/notebooks/nb_minimal_example.ipynb) in the [notebooks subdirectory](https://github.com/ohahn/DISCO-EB/tree/master/notebooks). It explains how to compute a matter power spectrum and take a derivative w.r.t. a cosmological parameter.

## Benchmarks 

See [BENCHMARKS.md](BENCHMARKS.md) for benchmark results on different hardware.

## Contributing and Licensing

See file CONTRIBUTING.md on how to contribute to the development. 

The software is licensed under GPL v3 (see file LICENSE).

## Citing in scientific publications or presentations

If you use DISCO-EB in your scientific work, you are required to acknowledge this by linking to this repository and citing the relevant papers:

- Hahn et al. 2024 [arXiv:2311.03291](https://arxiv.org/abs/2311.03291) [JCAP OA](https://doi.org/10.1088/1475-7516/2024/06/063)


## Neural Network Emulator

The `emulator/` directory contains a [CosmoPower](https://github.com/alessiospuriomancini/cosmopower)-style emulator for the matter power spectrum P(k). It learns the mapping from cosmological parameters to P(k) evaluated on a fixed k-grid, enabling fast inference without re-running the full Einstein-Boltzmann solver.

### Parameter space

The emulator covers six input parameters with the following default bounds:

| Parameter | Description | Default range |
|-----------|-------------|---------------|
| `omega_b` | Baryon density | [0.01865, 0.02625] |
| `omega_cdm` | Cold dark matter density | [0.05, 0.255] |
| `h` | Hubble parameter | [0.64, 0.82] |
| `n_s` | Spectral index | [0.84, 1.1] |
| `ln10^{10}A_s` | Amplitude of primordial power spectrum | [1.61, 3.91] |
| `z` | Redshift | [0.0, 5.0] |

### Generating training data

`emulator/training_data/generate_training_data.py` samples cosmologies via Latin Hypercube Sampling (LHS) and runs the full DISCO-EB solver on each to produce a P(k) dataset. Requires DISCO-EB and a GPU for reasonable throughput (~0.7 cosmologies/s on A100).

```bash
# Default: 10k cosmologies, 420 k-modes in [1e-5, 10] h/Mpc
sbatch emulator/training_data/gpu_job_generate.sh

# Custom sample count
sbatch emulator/training_data/gpu_job_generate.sh \
    --num-samples 5000 --seed 42 \
    --output ./emulator/training_data/my_dataset.npz
```

**Note:** LHS designs cannot be extended — generating additional samples requires a new seed and concatenating the two datasets.

### Finding the optimal batch size

`emulator/training_data/benchmark_batch_size.py` sweeps over vmap batch sizes to find peak GPU throughput before a large data generation run. Run this first on new hardware.

```bash
sbatch emulator/training_data/gpu_job_benchmark.sh
```

Results are saved to `emulator/training_data/benchmark_results.csv`.

### Generating Jacobians for Sobolev training

`emulator/training_data/generate_jacobians.py` computes ∂log₁₀P(k)/∂θ for each cosmology in an existing dataset using `jax.jacfwd` through DISCO-EB. These are required for Sobolev training. Throughput is ~0.14 Jacobians/s on A100 (~4–5× slower than forward-only).

The script supports sequential partial runs and auto-resumes from a checkpoint file if interrupted.

```bash
# First chunk (indices 0–4095, ~8.3 h on A100)
sbatch emulator/training_data/gpu_job_generate_jacobians.sh

# Next chunk
sbatch emulator/training_data/gpu_job_generate_jacobians.sh --start 4096

# Custom batch size or checkpoint frequency
sbatch emulator/training_data/gpu_job_generate_jacobians.sh \
    --start 0 --count 4096 --batch-size 8 --checkpoint-every 128
```

Once all chunks are generated, merge them into the training dataset:

```python
import numpy as np
td = np.load('emulator/training_data/training_data_10k.npz')
j0 = np.load('emulator/training_data/jacobians_0_4096.npz')
j1 = np.load('emulator/training_data/jacobians_4096_10000.npz')
dlogPk = np.concatenate([j0['dlogPk_dtheta'], j1['dlogPk_dtheta']], axis=0)
np.savez('emulator/training_data/training_data_10k.npz',
         cosmo_params_samples=td['cosmo_params_samples'],
         k_modes=td['k_modes'],
         power_spectra=td['power_spectra'],
         dlogPk_dtheta=dlogPk)
```

### Training the emulator

#### Standard training

`emulator/train.py` trains a feed-forward network with CosmoPower learnable activations. Features a 5-stage learning rate annealing schedule with early stopping and separate Adam optimisers for weights and activation hyperparameters. Training is done in log₁₀(P(k)) space for uniform accuracy across k-modes; `predict()` returns linear P(k).

```bash
# Default: 3×512 network, log-transform, 5-stage LR annealing 1e-2→1e-6
sbatch emulator/gpu_job_train.sh \
    --output emulator/runs/model_discoeb.pkl --seed 42
```

Key options:

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `training_data_10k.npz` | Input dataset |
| `--output` | `emulator/runs/model.pkl` | Saved model |
| `--n-hidden` | `512 512 512` | Hidden layer widths |
| `--learning-rates` | `1e-2 … 1e-6` | Adam LR per stage |
| `--batch-sizes` | `1024 × 5` | Mini-batch size per stage |
| `--val-split` | `0.1` | Fraction held out for validation |
| `--seed` | `5` | PRNG seed |

#### Sobolev training

`emulator/train_sobolev.py` augments the standard loss with a derivative term:

```
L = L_function + λ · L_derivative
```

where L_derivative matches the emulator's `jax.jacfwd`-computed gradients against the pre-computed DISCO-EB Jacobians stored in the dataset. The dataset must contain the `dlogPk_dtheta` key (see Jacobian generation above).

```bash
sbatch emulator/gpu_job_train_sobolev.sh \
    --output emulator/runs/model_sobolev_discoeb.pkl

# Custom λ (controls derivative loss weight)
sbatch emulator/gpu_job_train_sobolev.sh \
    --sobolev-lambda 0.1 \
    --output emulator/runs/model_sobolev_l0.1.pkl
```

Sobolev training is ~4–5× slower per epoch than standard training (due to `vmap(jacfwd(forward))` inside the backward pass), but yields 3–17× lower errors on both P(k) and gradients.

The trained model is saved as a `.pkl` file alongside training curves and loss history.

### Evaluating the emulator

#### P(k) only

```bash
sbatch emulator/gpu_job_evaluate.sh \
    --models emulator/runs/model_discoeb.pkl \
    --data emulator/training_data/training_data_disco_eb_custom_k.npz \
    --output-dir emulator/runs/eval_discoeb
```

#### P(k) + Jacobian comparison (standard vs Sobolev)

```bash
sbatch emulator/gpu_job_evaluate_sobolev.sh \
    --models emulator/runs/model_discoeb.pkl \
             emulator/runs/model_sobolev_discoeb.pkl \
    --labels standard sobolev \
    --data emulator/training_data/training_data_disco_eb_custom_k.npz \
    --output-dir emulator/runs/eval_sobolev_discoeb
```

Jacobian comparison plots are only generated when the evaluation dataset contains `dlogPk_dtheta`.

Each evaluation run produces:
- `eval_examples.png` — example P(k) curves with residuals
- `eval_statistics.png` — fractional error bands (median, 1σ, 2σ) and R²(k) vs k
- `eval_summary.png` — summary bar chart
- `eval_rms.png` / `eval_rms_pk.png` — normalised RMS error per k-mode on log axis
- `eval_rms_jac.png` — normalised RMS Jacobian error per k-mode, one panel per parameter
- `eval_deriv_comparison.png` — overlaid ∂log₁₀P/∂θ curves (standard vs Sobolev)
- CSV files with per-k and summary statistics

### EH approximation as a development testbed

`emulator/EH/` contains a self-contained version of the full pipeline using the Eisenstein–Hu (EH) analytic P(k) approximation in place of DISCO-EB. Because EH is ~1000× faster, it allows rapid iteration on architecture, training schedule, and Sobolev hyperparameters without paying the cost of running the full Boltzmann solver.

The EH pipeline is structurally identical to the DISCO-EB pipeline (same `train.py`, `train_sobolev.py`, `evaluate_sobolev.py`), making results directly transferable. Validated findings on EH:
- Sobolev training with λ=1 gives 3.5× improvement in median P(k) error and up to 17× in Jacobian errors relative to standard training
- Log-space training is essential for uniform accuracy across k-modes
- 3×512 architecture is sufficient for <0.1% P(k) accuracy at p95 with Sobolev training

## Required Python Packages
- JAX
- diffrax
- equinox
- jaxtyping
- jax_cosmo

