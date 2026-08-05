#!/bin/bash
#SBATCH --reservation=120GPU
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --time=04:00:00
#SBATCH --nodes=28
##SBATCH --exclude=lrz-hgx-h100-[001-002]
#SBATCH --qos="bigone"
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --job-name=TS_ROHF_AVAS_26_test
#SBATCH --output=logs/simple_test-%j.out
#SBATCH --error=logs/simple_test-%j.err

## set -euo pipefail

export ENROOT_CONNECT_TIMEOUT=120
export ENROOT_TRANSFER_TIMEOUT=4
export ENROOT_TRANSFER_RETRIES=4

## SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR=/dss/dsshome1/0C/di35hef/QSCI-NVIDIA/deployment/scale_skqd

CONT="$HOME/nvidia+pytorch+24.12-py3-skqd.sqsh"
MOUNTS="${SCRIPT_DIR}:${SCRIPT_DIR}"

mkdir -p "${SCRIPT_DIR}/logs" || true

srun --ntasks=112 --mpi=pmi2 \
    --container-image="${CONT}" \
    --container-mounts="${MOUNTS}" \
    --container-workdir="${SCRIPT_DIR}" \
    bash -c "hostname; nvidia-smi; /usr/lpp/mmfs/bin//mmlsmount all;"

