#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/home5/osavchenko/EB-DISCO-EMU/job_outputs/%x-%j-%N_slurm.out
module load 2024
module load Python/3.12.3-GCCcore-13.3.0
# source /gpfs/home5/osavchenko/venvs/eb/bin/activate
export OMP_NUM_THREADS=18


PORT=`shuf -i 5000-5999 -n 1`
PORT=8897
LOGIN_HOST=${SLURM_SUBMIT_HOST}-pub.snellius.surf.nl
BATCH_HOST=$(hostname)
# ssh -N -f -R ${PORT}:localhost:${PORT} ${BATCH_HOST}
echo "To connect to the notebook type the following command from your local terminal:"
echo "ssh -J ${USER}@${LOGIN_HOST} ${USER}@${BATCH_HOST} -L ${PORT}:localhost:${PORT}"
echo
echo "After connection is established in your local browser go to the address:"
echo "http://localhost:${PORT}"
python3 -m jupyter notebook --no-browser --port $PORT --NotebookApp.allow_origin='*' --NotebookApp.ip='0.0.0.0'
