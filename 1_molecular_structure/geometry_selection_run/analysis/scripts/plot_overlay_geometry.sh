#!/bin/bash
# SLURM resources — cluster-specific; edit for your site.
#SBATCH -J gpcr_pymol_gain_ovl
#SBATCH -p wolpy
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:0

set -e
set -o pipefail

# Submit from the RUN folder:   cd <run>; mkdir -p logs; sbatch analysis/scripts/plot_overlay_geometry.sh
# Under sbatch, SLURM_SUBMIT_DIR = that folder; when run directly, fall back to script location.
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  RUN_DIR="${SLURM_SUBMIT_DIR}"
else
  RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
DATA_DIR="${RUN_DIR}/analysis/data"
RESULTS_DIR="${RUN_DIR}/results"

# --- Headless PyMOL environment (edit for your site) ---
export QT_QPA_PLATFORM=offscreen
export PYOPENGL_PLATFORM=osmesa

OUT_DIR="${RESULTS_DIR}/overlay"
mkdir -p logs "${OUT_DIR}"

REF_PDB="${RUN_DIR}/build/step5_input.pdb"            # built system (gitignored, present locally)
SNAP_PDB="${DATA_DIR}/nh_distance/min_NH_distance.pdb"  # from get_minimum_nh_distance_geometry.sh

GAIN_RESI="173-395"     # alignment range (GAIN domain)
HLT_RESI="381-383"      # highlighted motif (HLT / GPS triad)
RAY_W="2400"; RAY_H="1800"; DPI="250"
TILT_X="-25"; TILT_Y="35"; TILT_Z="0"

[ -f "${REF_PDB}" ]  || { echo "ERROR: missing REF_PDB:  ${REF_PDB}";  exit 1; }
[ -f "${SNAP_PDB}" ] || { echo "ERROR: missing SNAP_PDB: ${SNAP_PDB}"; exit 1; }

OUT_GAIN_PNG="${OUT_DIR}/overlay_gain_fixed.png"
OUT_FULL_PNG="${OUT_DIR}/overlay_full.png"
OUT_HLT_PNG="${OUT_DIR}/overlay_gain_fixed_with_hlt.png"
OUT_HLT_ONLY_PNG="${OUT_DIR}/overlay_hlt_only.png"
OUT_HLT_TILT_PNG="${OUT_DIR}/overlay_hlt_only_tilted.png"
OUT_LABEL_PNG="${OUT_DIR}/overlay_hlt_labels.png"

PML_TEMPLATE="${RUN_DIR}/analysis/scripts/render_overlay_gain_align.template.pml"
[ -f "${PML_TEMPLATE}" ] || { echo "ERROR: missing template: ${PML_TEMPLATE}"; exit 1; }
PML_JOB="${OUT_DIR}/_render_overlay_gain_align.pml"

sed \
  -e "s|__REF_PDB__|${REF_PDB}|g" \
  -e "s|__SNAP_PDB__|${SNAP_PDB}|g" \
  -e "s|__GAIN_RESI__|${GAIN_RESI}|g" \
  -e "s|__HLT_RESI__|${HLT_RESI}|g" \
  -e "s|__OUT_GAIN_PNG__|${OUT_GAIN_PNG}|g" \
  -e "s|__OUT_FULL_PNG__|${OUT_FULL_PNG}|g" \
  -e "s|__OUT_HLT_PNG__|${OUT_HLT_PNG}|g" \
  -e "s|__RAY_W__|${RAY_W}|g" \
  -e "s|__RAY_H__|${RAY_H}|g" \
  -e "s|__DPI__|${DPI}|g" \
  -e "s|__OUT_HLT_ONLY_PNG__|${OUT_HLT_ONLY_PNG}|g" \
  -e "s|__OUT_HLT_TILT_PNG__|${OUT_HLT_TILT_PNG}|g" \
  -e "s|__TILT_X__|${TILT_X}|g" \
  -e "s|__TILT_Y__|${TILT_Y}|g" \
  -e "s|__TILT_Z__|${TILT_Z}|g" \
  -e "s|__OUT_LABEL_PNG__|${OUT_LABEL_PNG}|g" \
  "${PML_TEMPLATE}" > "${PML_JOB}"

echo "GAIN overlay render -> ${OUT_DIR}"
pymol -cq "${PML_JOB}"
ls -lh "${OUT_DIR}"/*.png
