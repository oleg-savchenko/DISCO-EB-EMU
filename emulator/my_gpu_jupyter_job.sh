#!/bin/bash
#SBATCH --job-name=jupyter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=03:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
#
# JupyterLab on a GPU node of Sol.
#   sbatch emulator/my_gpu_jupyter_job.sh        then read the connection lines in job_outputs/jupyter-<id>-*.out
#
# The server runs from the shared env /cfs/data/olsa2593/envs/jupyter inside the Ubuntu 22.04
# container (~/bin/crun). Pick the kernel per notebook: "Python (discoeb)" or "Python (jaxemu)"
# (registered in ~/.local/share/jupyter/kernels). The upstream DISCO-EB env discoeb2 needs the
# 24.04 container and cannot be a kernel of this server; run its scripts via sol/crun24.
# No srun: Sol nodes are shared (select/linear) and a bare srun would start several copies.
export OMP_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # several kernels can share the GPU

PORT=$(shuf -i 8800-8999 -n 1)
LOGIN_HOST=sol-login.fysik.su.se
BATCH_HOST=$(hostname)
echo "To connect, run this from your local terminal:"
echo "  ssh -J ${USER}@${LOGIN_HOST} ${USER}@${BATCH_HOST} -N -L ${PORT}:localhost:${PORT}"
echo "then open the http://localhost:${PORT}/lab?token=... URL printed below."
echo
cd /cfs/home/olsa2593/EB-DISCO-EMU
$HOME/bin/crun -e jupyter jupyter lab --no-browser --ip=127.0.0.1 --port=$PORT
