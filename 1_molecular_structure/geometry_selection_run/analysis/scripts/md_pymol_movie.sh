#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROD_DIR="${RUN_DIR}/production"
RESULTS_DIR="${RUN_DIR}/results"

TPR="${PROD_DIR}/step7_1.tpr"
XTC="${PROD_DIR}/step7_1.xtc"

OUTDIR="${RESULTS_DIR}/movie/full_protein"   # large (frames/dcd/mp4) -> gitignore
mkdir -p "${OUTDIR}/frames"

# --- Ensure gmx / pymol / ffmpeg are on PATH for your environment (edit as needed) ---

echo "Using gmx: $(command -v gmx)"; gmx --version | head -n 5; echo ""
cd "$OUTDIR"

# 1) PBC-fix + center (1=Protein center, 0=System output)
printf "1\n0\n" | gmx trjconv -quiet -s "$TPR" -f "$XTC" -o centered.xtc -pbc mol -center
# 2) PDB snapshot (System)
printf "0\n" | gmx trjconv -quiet -s "$TPR" -f centered.xtc -o system.pdb -dump 0
# 3) DCD for PyMOL (System)
printf "0\n" | gmx trjconv -quiet -s "$TPR" -f centered.xtc -o traj.dcd

cat > render_movie.pml <<'PML'
reinitialize
load system.pdb, sys
load_traj traj.dcd, sys
bg_color white
set orthoscopic, on
set antialias, 2
select prot, polymer.protein
select memb, resn PLPC+POPC+PLPI+PLPE+POPI+POPE
hide everything
show cartoon, prot
show sticks, memb
color slate, prot
color gray70, memb
zoom prot or memb, 8
python
from pymol import cmd
n = cmd.count_states("sys")
cmd.mset(f"1 -{n}")
cmd.mpng("frames/frame_", 1, n)
python end
quit
PML

pymol -cq render_movie.pml
ffmpeg -start_number 1 -framerate 1 -i frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p md_movie.mp4
echo "Movie: $OUTDIR/md_movie.mp4"
