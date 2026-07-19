#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROD_DIR="${RUN_DIR}/production"
RESULTS_DIR="${RUN_DIR}/results"

TPR="${PROD_DIR}/step7_1.tpr"
XTC="${PROD_DIR}/step7_1.xtc"

SEL_QM='(resname HSE and resnr 381) or (resname LEU and resnr 382) or (resname THR and resnr 383)'
SEL_ANCHOR='(resname LEU and resnr 382) and (name N or name CA or name C or name O)'

OUTDIR="${RESULTS_DIR}/movie/qm_region"   # large -> gitignore
OUTFILE="qm_region"
FPS=1
mkdir -p "${OUTDIR}/frames"
cd "$OUTDIR"

command -v gmx    >/dev/null 2>&1 || { echo "ERROR: gmx not found";   exit 1; }
command -v pymol  >/dev/null 2>&1 || { echo "ERROR: pymol not found"; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "ERROR: ffmpeg not found";exit 1; }

echo "[1/5] full-system index"
echo "q" | gmx make_ndx -quiet -f "$TPR" -o index_full.ndx >/dev/null
echo "[2/5] selection groups"
gmx select -quiet -s "$TPR" -f "$XTC" -on qm.ndx     -select "$SEL_QM"
gmx select -quiet -s "$TPR" -f "$XTC" -on anchor.ndx -select "$SEL_ANCHOR"
cat index_full.ndx qm.ndx anchor.ndx > index_all.ndx

SYSTEM_GID=0
NGROUPS="$(grep -c '^\[' index_all.ndx)"
QM_GID=$((NGROUPS - 2))
ANCHOR_GID=$((NGROUPS - 1))
echo "  SYSTEM=${SYSTEM_GID} QM=${QM_GID} ANCHOR=${ANCHOR_GID}"

echo "[3/5] PBC-clean"
gmx trjconv -quiet -s "$TPR" -f "$XTC" -n index_all.ndx -pbc mol -o pbc_clean_full.xtc << E
${SYSTEM_GID}
E
echo "[4/5] fit rot+trans to anchor"
gmx trjconv -quiet -s "$TPR" -f pbc_clean_full.xtc -n index_all.ndx -fit rot+trans -o fit_full.xtc << E
${ANCHOR_GID}
${SYSTEM_GID}
E
echo "[5/5] extract QM"
gmx trjconv -quiet -s "$TPR" -f fit_full.xtc -n index_all.ndx -o "${OUTFILE}.xtc" << E
${QM_GID}
E
gmx trjconv -quiet -s "$TPR" -f fit_full.xtc -n index_all.ndx -dump 0 -o "${OUTFILE}.pdb" << E
${QM_GID}
E

cat > render_qm_movie.pml <<'PML'
reinitialize
load qm_region.pdb, qm
load_traj qm_region.xtc, qm
bg_color white
set ray_opaque_background, off
set orthoscopic, on
set antialias, 2
hide everything
show sticks, qm
set stick_radius, 0.25, qm
show spheres, (qm and name ND1+OG1+HG1)
set sphere_scale, 0.35, (qm and name ND1+OG1+HG1)
zoom qm, 5
python
from pymol import cmd
n = cmd.count_states("qm")
cmd.mset(f"1 -{n}")
cmd.mpng("frames/frame_", 1, n)
python end
quit
PML

pymol -cq render_qm_movie.pml
ffmpeg -y -start_number 1 -framerate "${FPS}" -i frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p "${OUTFILE}.mp4"
echo "Movie: ${OUTDIR}/${OUTFILE}.mp4"
