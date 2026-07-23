#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROD_DIR="${RUN_DIR}/production"
DATA_DIR="${RUN_DIR}/analysis/data"

TPR="${PROD_DIR}/step7_1.tpr"
XTC="${PROD_DIR}/step7_1.xtc"
NH_XVG="${DATA_DIR}/nh_distance/nh_dist.xvg"        # created by nh_distance.sh
OUTFILE="${DATA_DIR}/nh_distance/min_NH_distance"   # writes .gro and .pdb

# 0 = System (protein+membrane+solvent) -> large; use 1 for protein-only
WRITE_GROUP=0

tmin=$(python3 - <<PY
import numpy as np
d = np.loadtxt("${NH_XVG}", comments=["@", "#"])
print(d[d[:,1].argmin(), 0])
PY
)

echo "Min N-H distance at t = ${tmin} ps"
echo "${WRITE_GROUP}" | gmx trjconv -quiet -s "${TPR}" -f "${XTC}" -o "${OUTFILE}.gro" -dump "${tmin}"
echo "${WRITE_GROUP}" | gmx trjconv -quiet -s "${TPR}" -f "${XTC}" -o "${OUTFILE}.pdb" -dump "${tmin}"
echo "Done."
ls -lh "${OUTFILE}.gro" "${OUTFILE}.pdb"
