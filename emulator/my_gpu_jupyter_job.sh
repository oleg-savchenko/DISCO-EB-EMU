#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=ampere
#SBATCH --account=cops
#SBATCH --time=03:00:00
#SBATCH --output=/cfs/home/olsa2593/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
# Sol: host glibc is too old for JAX, so Python runs in the Ubuntu 22.04 container
# (~/bin/crun) with the env built by sol/setup_env_sol.sh. No srun: Sol nodes are shared
# (select/linear) and a bare srun would start several copies.
PY="$HOME/bin/crun -e discoeb python"
export OMP_NUM_THREADS=8


PORT=`shuf -i 5000-5999 -n 1`
PORT=8897
LOGIN_HOST=sol-login.fysik.su.se
BATCH_HOST=$(hostname)
# ssh -N -f -R ${PORT}:localhost:${PORT} ${BATCH_HOST}
echo "To connect to the notebook type the following command from your local terminal:"
echo "ssh -J ${USER}@${LOGIN_HOST} ${USER}@${BATCH_HOST} -L ${PORT}:localhost:${PORT}"
echo
echo "After connection is established in your local browser go to the address:"
echo "http://localhost:${PORT}"
$PY -m jupyter notebook --no-browser --port $PORT --NotebookApp.allow_origin='*' --NotebookApp.ip='0.0.0.0'
