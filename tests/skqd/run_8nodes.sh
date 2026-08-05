#!/bin/bash
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --time=02:00:00
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --job-name=skqd-8n32g
#SBATCH --output=logs/skqd-8n32g-%j.out
#SBATCH --error=logs/skqd-8n32g-%j.err
## Uncomment if BayernKI has a dedicated reservation/QoS active for this project
## (see ../scale_skqd_bayernki/test_job120gpus.sh):
##SBATCH --reservation=120GPU
##SBATCH --qos=bigone

set -euo pipefail

export ENROOT_CONNECT_TIMEOUT=120
export ENROOT_TRANSFER_TIMEOUT=4
export ENROOT_TRANSFER_RETRIES=4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Container image. Built from an NVIDIA PyTorch base + cudaq/cupy/mpi4py.
# Last known-good run used cudaq 0.13 via this image. To move to cudaq
# 0.14/0.15, build a new .sqsh and point CONT at it -- see README.md.
CONT="$HOME/nvidia+pytorch+24.12-py3-skqd.sqsh"
MOUNTS="${SCRIPT_DIR}:${SCRIPT_DIR}"

DATA_FILE="${SCRIPT_DIR}/skqd_data.pkl"
OUTPUT_CSV="${SCRIPT_DIR}/skqd_scaling_results.csv"
NTASKS=32  # 8 nodes x 4 GPUs

mkdir -p "${SCRIPT_DIR}/logs"

if [ ! -f "${DATA_FILE}" ]; then
    echo "ERROR: ${DATA_FILE} not found."
    echo "Generate it first, e.g.:"
    echo "  python skqd_example.py --save_only --data_pickle ${DATA_FILE}"
    exit 1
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
