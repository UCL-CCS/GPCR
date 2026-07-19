#!/usr/bin/env bash
set -euo pipefail

# Resolve the run folder from this script's own location (<run>/analysis/scripts/).
RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROD_DIR="${RUN_DIR}/production"          # production trajectory (large, gitignored)
DATA_DIR="${RUN_DIR}/analysis/data"

TPR="${PROD_DIR}/step7_1.tpr"
XTC="${PROD_DIR}/step7_1.xtc"

OUTDIR="${DATA_DIR}/nh_distance"
mkdir -p "$OUTDIR"

gmx distance -quiet -s "$TPR" -f "$XTC" \
  -select 'resname HSE and resnr 381 and atomname ND1 plus resname THR and resnr 383 and atomname HG1' \
  -oall "$OUTDIR/nh_dist.xvg"
