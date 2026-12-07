#!/bin/bash
# Build the Python env for DISCO-EB + the emulator pipeline on Sol (fysik.su.se).
#
#   bash sol/setup_env_sol.sh            # from a Sol login shell (re-execs inside the container)
#
# Result: /cfs/data/olsa2593/envs/discoeb
#   - JAX/CUDA12 stack pinned to the same versions as the `jaxemu` env
#     (sol/constraints_jaxemu.txt = `uv pip freeze` of jaxemu, local packages removed).
#     Identical versions let uv hardlink the files from its shared cache, so the env
#     takes almost no extra disk space.
#   - jax_cosmo (required by discoeb.background), pytest, pytest-benchmark
#   - setuptools<81 (deviates from jaxemu's 84.x): jax_cosmo 0.1.0 imports pkg_resources,
#     which setuptools removed in later versions
#   - this repo installed editable (`import discoeb` -> ./src/discoeb)
#
# Use:  ~/bin/crun -e discoeb python emulator/train.py ...
#
# Host is CentOS 7 (glibc 2.17); jaxlib needs a newer glibc, so everything runs inside the
# Ubuntu 22.04 container via ~/bin/crun.

set -euo pipefail
if [ ! -d /.singularity.d ]; then exec "$HOME/bin/crun" bash "$0" "$@"; fi

REPO=$(cd "$(dirname "$0")/.." && pwd)
SW=/cfs/data/olsa2593/sw
ENV=${ENV:-/cfs/data/olsa2593/envs/discoeb}
export PATH=$SW/bin:$PATH UV_PYTHON_INSTALL_DIR=$SW/python UV_CACHE_DIR=/cfs/data/olsa2593/.cache/uv UV_PYTHON_INSTALL_BIN=0

[ -e "$ENV" ] && { echo "[setup_env_sol] $ENV already exists; remove it first to rebuild" >&2; exit 1; }

uv venv -q --python 3.12 "$ENV"
source "$ENV/bin/activate"
uv pip install -c "$REPO/sol/constraints_jaxemu.txt" \
  "jax[cuda12]" diffrax equinox lineax jaxtyping optax \
  numpy scipy matplotlib scikit-learn tqdm "setuptools<81" \
  jax_cosmo pytest pytest-benchmark
uv pip install -c "$REPO/sol/constraints_jaxemu.txt" -e "$REPO"
deactivate
echo "[setup_env_sol] done: $ENV"
