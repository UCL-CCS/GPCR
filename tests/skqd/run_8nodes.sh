#!/bin/bash
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --time=02:00:00
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --job-name=skqd-8n32g
#SBATCH --output=logs/skqd-8n32g-%j.out
#SBATCH --error=logs/skqd-8n32g-%j.err
## Required: default QOS caps at gres/gpu=8, this job needs 32 (8 nodes x 4
## GPUs) -- confirmed via `sacctmgr show qos`, only "bigone" allows enough.
##SBATCH --qos=bigone
## Uncomment too if `scontrol show reservation 120GPU` shows it's still
## active (see ../scale_skqd_bayernki/test_job120gpus.sh):
##SBATCH --reservation=120GPU

set -euo pipefail

export ENROOT_CONNECT_TIMEOUT=120
export ENROOT_TRANSFER_TIMEOUT=4
export ENROOT_TRANSFER_RETRIES=4

# NOT $(dirname "${BASH_SOURCE[0]}") -- sbatch copies this script into
# slurmd's per-job spool dir on the compute node and runs that copy, so
# $BASH_SOURCE would resolve there instead of the real script location.
# $SLURM_SUBMIT_DIR is SLURM's own answer to this: wherever `sbatch` was
# actually invoked from.
SCRIPT_DIR="${SLURM_SUBMIT_DIR}"

# Container image. Built from an NVIDIA PyTorch base + cudaq 0.15.0/cupy/
# mpi4py (see README.md for the build recipe). Images now live under
# ~/enroot/ rather than directly under $HOME.
CONT="$HOME/enroot/nvidia+pytorch+skqd-cudaq0.15.0.sqsh"
MOUNTS="${SCRIPT_DIR}:${SCRIPT_DIR}"

DATA_FILE="${SCRIPT_DIR}/skqd_data.pkl"
OUTPUT_CSV="${SCRIPT_DIR}/skqd_scaling_results.csv"
NTASKS=32  # 8 nodes x 4 GPUs

mkdir -p "${SCRIPT_DIR}/logs"

## Auto-generate the Krylov subspace data if it doesn't exist yet, as a
## single-GPU step within this same allocation, before the distributed run.
## Note: if you submit run_2nodes.sh/run_4nodes.sh/run_8nodes.sh together
## before skqd_data.pkl exists, each would race to generate it -- run one
## first (or the standalone srun command in README.md) to avoid that.
if [ ! -f "${DATA_FILE}" ]; then
    echo "  ${DATA_FILE} not found -- generating it first (single GPU)..."
    CUPY_CACHE_DIR="${SCRIPT_DIR}/cupy_cache" srun --ntasks=1 --gres=gpu:1 \
        --container-image="${CONT}" \
        --container-mounts="${MOUNTS}" \
        --container-workdir="${SCRIPT_DIR}" \
        python "${SCRIPT_DIR}/skqd_example.py" \
            --save_only --data_pickle "${DATA_FILE}"
fi

## Run python directly as the container command (no `bash -c` wrapper).
## Newer NVIDIA cuda-quantum images have been seen to fail with
## "cannot execute binary file" when bash is invoked explicitly as the
## container command -- passing python directly sidesteps that.
CUPY_CACHE_DIR="${SCRIPT_DIR}/cupy_cache" srun --ntasks="${NTASKS}" --mpi=pmi2 \
    --container-image="${CONT}" \
    --container-mounts="${MOUNTS}" \
    --container-workdir="${SCRIPT_DIR}" \
    python "${SCRIPT_DIR}/distributed_postprocessing.py" \
        --data "${DATA_FILE}" --tile_size 32 --output_csv "${OUTPUT_CSV}"
