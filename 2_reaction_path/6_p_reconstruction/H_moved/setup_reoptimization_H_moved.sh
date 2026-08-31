#!/bin/bash
#
# setup_reoptimization_H_moved.sh
#
# P reconstruction, H_moved branch: reoptimize the reaction path with water
# 91430 promoted into the QM region, and with a variant in which the hydroxide
# is relocated onto that water.
#
# Jobs
# ----
#   R_free          free          free_R/R_b3lyp/reopt.gro
#   T1_rest         rc1/rc2 held  b3lyp_restrained/T1_restr/reopt.gro
#   TH_rest         rc1/rc2 held  b3lyp_restrained/TH_restr/reopt.gro
#   E_free          free          free_E/E_nc28_b3lyp/reopt.gro
#   E_H_swap_free   free          input/E_H_swap.gro
#
# rc1 = His381:ND1 - Thr383:HG1,  rc2 = Leu382:C - Thr383:OG1, held at the
# values used in 2_qmmm_reoptimization/b3lyp_restrained so the two sets compare.
#
# E_H_swap.gro is free_E/E_nc28_b3lyp/reopt.gro with the water-91430 proton
# nearer the acyl carbon (H1) relocated onto the hydroxide oxygen at a normal
# water geometry (O-H 0.970 Å, H-O-H 104.5°). Water 11640 becomes neutral and
# 91430 becomes the hydroxide, moving the nucleophile onto the oxygen already
# nearest the carbon. Exactly one .gro line differs from E_free's source.
#
# QM charge stays -1: a neutral water adds none, and moving a proton between two
# QM oxygens redistributes charge inside the region without changing its total.
# No new &LINK sections either - a water has no covalent bond to MM, so the
# boundary and its link atoms are unchanged.
#
# frozen_outer is reused from b3lyp_restrained. Recomputing it for 166 QM atoms
# moves 3 atoms out of ~1150; reusing keeps these runs comparable with the
# 163-atom set.
#
# Output: this directory, one subdirectory per job.

set -e

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

GMX_CMD="gmx_mpi_d"
PYTHON="${PYTHON:-python3}"

# ============================================================================
# PATHS
# ============================================================================

# --- Repo locations, resolved from this script's own path ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REACTION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"        # 2_reaction_path
REPO_ROOT="$(cd "${REACTION_DIR}/.." && pwd)"            # repo root
HELPERS="${REACTION_DIR}/scripts/helpers"
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"

B3LYP_REOPT_DIR="${REACTION_DIR}/2_qmmm_reoptimization/b3lyp_restrained"
FREE_R_DIR="${REACTION_DIR}/2_qmmm_reoptimization/free_R"
FREE_E_DIR="${REACTION_DIR}/2_qmmm_reoptimization/free_E"

TOP_FILE="$MOL/build/topol.top"
BASE_INDEX="$B3LYP_REOPT_DIR/combined_index.ndx"
BASE_CP2K="$B3LYP_REOPT_DIR/cp2k_b3lyp.inp"

EXTEND_PY="$HELPERS/extend_qm_region.py"

OUTPUT_DIR="$SCRIPT_DIR"
INPUT_DIR="$SCRIPT_DIR/input"

# ============================================================================
# PARAMETERS
# ============================================================================

QM_CHARGE=-1
ADD_QM="407526 407527 407528"      # water 91430: OH2, H1, H2
EMTOL=10
EMSTEP=0.0001
NSTEPS=30000
NSTXOUT=10
PULL_K=250000
CPUS=32

# ============================================================================
# JOBS: LABEL:MODE:RC1:RC2:SOURCE_GRO      (mode "free" ignores rc1/rc2)
# ============================================================================

JOBS=(
    "R_free:free:-:-:$FREE_R_DIR/R_b3lyp/reopt.gro"
    "T1_rest:rest:0.100:0.140:$B3LYP_REOPT_DIR/T1_restr/reopt.gro"
    "TH_rest:rest:0.105:0.145:$B3LYP_REOPT_DIR/TH_restr/reopt.gro"
    "E_free:free:-:-:$FREE_E_DIR/E_nc28_b3lyp/reopt.gro"
    "E_H_swap_free:free:-:-:$INPUT_DIR/E_H_swap.gro"
)

echo "============================================================"
echo "P reconstruction (H_moved): reoptimization, QM + water 91430"
echo "============================================================"
echo ""
echo "  QM region: 166 atoms (v10 + water 91430), charge=$QM_CHARGE"
echo "  B3LYP/DZVP+ADMM, emtol=$EMTOL, emstep=$EMSTEP, nsteps=$NSTEPS"
echo ""
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    mode=$(echo "$job"  | cut -d: -f2)
    src=$(echo "$job"   | cut -d: -f5)
    echo "  $label: $mode ← $(basename $(dirname $src))/$(basename $src)"
done
echo ""
echo "  Output: $OUTPUT_DIR"
echo ""

# ============================================================================
# VALIDATE
# ============================================================================

echo "Checking inputs..."
MISSING=false
for f in "$TOP_FILE" "$BASE_INDEX" "$BASE_CP2K" "$EXTEND_PY"; do
    [ ! -f "$f" ] && echo "  ERROR: $f" && MISSING=true || echo "  OK: $(basename $f)"
done
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    src=$(echo "$job"   | cut -d: -f5)
    [ ! -f "$src" ] && echo "  ERROR: $label source: $src" && MISSING=true || echo "  OK: $label GRO"
done
[ "$MISSING" = true ] && exit 1
$PYTHON -c "import numpy" 2>/dev/null || { echo "ERROR: numpy not available to $PYTHON"; exit 1; }
echo ""

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

# ============================================================================
# Step 1: Extend the QM region (index + CP2K QM_KIND blocks, kept consistent)
# ============================================================================

echo "Step 1: Extending the QM region to 166 atoms..."

NDX_NEW="$OUTPUT_DIR/combined_index_H_moved.ndx"
CP2K_NEW="$OUTPUT_DIR/cp2k_b3lyp_H_moved.inp"

$PYTHON "$EXTEND_PY" \
    --ndx "$BASE_INDEX" --cp2k "$BASE_CP2K" \
    --gro "$FREE_E_DIR/E_nc28_b3lyp/reopt.gro" \
    --add $ADD_QM \
    --out-ndx "$NDX_NEW" --out-cp2k "$CP2K_NEW"
echo ""

# ============================================================================
# Step 2: Per-job setup
# ============================================================================

echo "Step 2: Setting up jobs..."

for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    MODE=$(echo "$job"  | cut -d: -f2)
    RC1=$(echo "$job"   | cut -d: -f3)
    RC2=$(echo "$job"   | cut -d: -f4)
    SRC_GRO=$(echo "$job" | cut -d: -f5)

    WORK_DIR="$OUTPUT_DIR/$label"
    mkdir -p "$WORK_DIR/logs"

    cp "$SRC_GRO" "$WORK_DIR/conf.gro"
    cp "$CP2K_NEW" "$WORK_DIR/cp2k_opt.inp"

    if [ "$MODE" = "rest" ]; then
        DESC="restrained (rc1=${RC1}, rc2=${RC2} nm)"
        PULL_BLOCK="
; === PULL CODE: rc1 (N-H) and rc2 (C-O) held ===
pull                     = yes
pull-nstxout             = ${NSTXOUT}
pull-nstfout             = ${NSTXOUT}
pull-ngroups             = 4
pull-ncoords             = 2

pull-group1-name         = His381_ND1
pull-group2-name         = Thr383_HG1
pull-group3-name         = Thr383_OG1
pull-group4-name         = Leu382_C

; RC1: His381:ND1 - Thr383:HG1
pull-coord1-type         = umbrella
pull-coord1-geometry     = distance
pull-coord1-dim          = Y Y Y
pull-coord1-groups       = 1 2
pull-coord1-k            = ${PULL_K}
pull-coord1-init         = ${RC1}
pull-coord1-start        = no
pull-coord1-rate         = 0

; RC2: Leu382:C - Thr383:OG1
pull-coord2-type         = umbrella
pull-coord2-geometry     = distance
pull-coord2-dim          = Y Y Y
pull-coord2-groups       = 4 3
pull-coord2-k            = ${PULL_K}
pull-coord2-init         = ${RC2}
pull-coord2-start        = no
pull-coord2-rate         = 0
"
    else
        DESC="free"
        PULL_BLOCK="
; NO PULL CODE — free optimization
"
    fi

    echo ""
    echo "  Setting up: $label ($DESC)"

    # --- MDP ---
    cat > "$WORK_DIR/reopt.mdp" << MDP_EOF
; ${label} — B3LYP/DZVP+ADMM — QM region 166 atoms (v10 + water 91430)
; ${DESC}, emtol=$EMTOL

integrator               = steep
emtol                    = ${EMTOL}
emstep                   = ${EMSTEP}
nsteps                   = ${NSTEPS}

nstlog                   = 1
nstcalcenergy            = 1
nstenergy                = 1
nstxout                  = 0
nstfout                  = 0
nstxout-compressed       = ${NSTXOUT}
compressed-x-grps        = QMatoms

cutoff-scheme            = Verlet
nstlist                  = 40
pbc                      = xyz
verlet-buffer-tolerance  = 0.005

coulombtype              = PME
rcoulomb                 = 1.2
fourierspacing           = 0.12
pme-order                = 4

vdw-type                 = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2

tcoupl                   = No
pcoupl                   = No
constraints              = none

freezegrps               = frozen_outer
freezedim                = Y Y Y
${PULL_BLOCK}
; QM/MM
qmmm-cp2k-active         = true
qmmm-cp2k-qmgroup        = QMatoms
qmmm-cp2k-qmmethod       = INPUT
qmmm-cp2k-qmcharge       = ${QM_CHARGE}
qmmm-cp2k-qmmultiplicity = 1
MDP_EOF

    # --- Diagnostic, shared by all jobs ---
    cat > "$WORK_DIR/analyze.awk" << 'AWKEOF'
# Protonation state of both candidate nucleophiles plus the reacting geometry.
# Atoms are addressed by line position (NR-2 = 1-based atom index) because the
# .gro residue-number field wraps at 99999 and several TIP3 residues share a
# printed number.
function dst(ax,ay,az, bx,by,bz) { return sqrt((ax-bx)^2+(ay-by)^2+(az-bz)^2)*10 }
function ang(ax,ay,az, bx,by,bz, cx,cy,cz,   ux,uy,uz,vx,vy,vz,du,dv,cs) {
    ux=ax-bx; uy=ay-by; uz=az-bz; vx=cx-bx; vy=cy-by; vz=cz-bz
    du=sqrt(ux*ux+uy*uy+uz*uz); dv=sqrt(vx*vx+vy*vy+vz*vz)
    cs=(ux*vx+uy*vy+uz*vz)/(du*dv)
    if (cs> 1) cs= 1
    if (cs<-1) cs=-1
    return atan2(sqrt(1-cs*cs), cs) * 57.2957795130823
}
NR > 2 {
    i = NR - 2
    x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
    if (i==168156) { Ax=x;  Ay=y;  Az=z  }     # water 11640 O
    if (i==168157) { a1x=x; a1y=y; a1z=z }
    if (i==168158) { a2x=x; a2y=y; a2z=z }
    if (i==407526) { Bx=x;  By=y;  Bz=z  }     # water 91430 O
    if (i==407527) { b1x=x; b1y=y; b1z=z }
    if (i==407528) { b2x=x; b2y=y; b2z=z }
    if (i==5999)   { Dx=x;  Dy=y;  Dz=z  }     # His381 ND1
    if (i==6011)   { CAx=x; CAy=y; CAz=z }
    if (i==6026)   { Cx=x;  Cy=y;  Cz=z  }     # Leu382 C
    if (i==6027)   { Ox=x;  Oy=y;  Oz=z  }     # Leu382 O
    if (i==6028)   { Nx=x;  Ny=y;  Nz=z  }     # Thr383 N
    if (i==6034)   { Gx=x;  Gy=y;  Gz=z  }     # Thr383 OG1
    if (i==6035)   { Hx=x;  Hy=y;  Hz=z  }     # "Thr383 HG1"
}
END {
    nA = 0
    if (dst(Ax,Ay,Az, a1x,a1y,a1z) < 1.3) nA++
    if (dst(Ax,Ay,Az, a2x,a2y,a2z) < 1.3) nA++
    if (dst(Ax,Ay,Az, b1x,b1y,b1z) < 1.3) nA++
    nB = 0
    if (dst(Bx,By,Bz, b1x,b1y,b1z) < 1.3) nB++
    if (dst(Bx,By,Bz, b2x,b2y,b2z) < 1.3) nB++
    if (dst(Bx,By,Bz, a2x,a2y,a2z) < 1.3) nB++
    s  = ang(Ox,Oy,Oz, Cx,Cy,Cz, Gx,Gy,Gz)
    s += ang(Ox,Oy,Oz, Cx,Cy,Cz, CAx,CAy,CAz)
    s += ang(Gx,Gy,Gz, Cx,Cy,Cz, CAx,CAy,CAz)
    printf "    water 11640: %d H (%-9s)  O-C %6.3f A\n", nA,
           (nA==1 ? "HYDROXIDE" : (nA==2 ? "water" : "?")), dst(Ax,Ay,Az, Cx,Cy,Cz)
    printf "    water 91430: %d H (%-9s)  O-C %6.3f A\n", nB,
           (nB==1 ? "HYDROXIDE" : (nB==2 ? "water" : "?")), dst(Bx,By,Bz, Cx,Cy,Cz)
    printf "    C=O %6.3f   C-OG1 %6.3f   N-C %6.3f   ND1-HG1 %6.3f   OG1-HG1 %6.3f A\n",
           dst(Cx,Cy,Cz, Ox,Oy,Oz), dst(Cx,Cy,Cz, Gx,Gy,Gz), dst(Nx,Ny,Nz, Cx,Cy,Cz),
           dst(Dx,Dy,Dz, Hx,Hy,Hz), dst(Gx,Gy,Gz, Hx,Hy,Hz)
    printf "    sum of angles at C %6.1f deg   91430 H-bonds to C=O: %5.2f %5.2f A\n", s,
           dst(Ox,Oy,Oz, b1x,b1y,b1z), dst(Ox,Oy,Oz, b2x,b2y,b2z)
    # 4 protons upstream of the water deprotonation (R, T1), 3 from TH onward
    if (nA + nB != 3 && nA + nB != 4)
        printf "    *** proton count changed: %d + %d ***\n", nA, nB
}
AWKEOF

    # --- SLURM ---
    cat > "$WORK_DIR/run.slurm" << SLURMEOF
#!/bin/bash
#SBATCH -J hm_${label}
#SBATCH -p wolpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=0
#SBATCH -o ${WORK_DIR}/slurm_%j.out
#SBATCH -e ${WORK_DIR}/slurm_%j.err

echo "H_moved reopt: ${label} (B3LYP/DZVP+ADMM, 166 QM atoms, ${DESC})"
echo "Host: \$(hostname), Start: \$(date)"

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

cd ${WORK_DIR}

echo ""
echo "Starting geometry:"
awk -f analyze.awk conf.gro
echo ""

gmx_mpi_d grompp \\
    -f reopt.mdp \\
    -c conf.gro \\
    -p ${TOP_FILE} \\
    -n ${NDX_NEW} \\
    -qmi cp2k_opt.inp \\
    -o reopt.tpr \\
    -maxwarn 5 2>&1

if [ ! -f reopt.tpr ]; then
    echo "ERROR: grompp failed"
    exit 1
fi

gmx_mpi_d mdrun \\
    -s reopt.tpr \\
    -x reopt.xtc \\
    -c reopt.gro \\
    -e reopt.edr \\
    -g reopt.log \\
    -ntomp \${SLURM_CPUS_PER_TASK} 2>&1

echo "Done: \$(date)"
grep -E "converge|Fmax" reopt.log | tail -3

echo ""
echo "Final geometry:"
awk -f analyze.awk reopt.gro
SLURMEOF
    chmod +x "$WORK_DIR/run.slurm"

    # --- grompp now, so the .tpr exists before submission ---
    echo "    Running grompp..."
    cd "$WORK_DIR"
    $GMX_CMD grompp \
        -f reopt.mdp \
        -c conf.gro \
        -p "$TOP_FILE" \
        -n "$NDX_NEW" \
        -qmi cp2k_opt.inp \
        -o reopt.tpr \
        -maxwarn 5 > grompp.log 2>&1 || true

    if [ ! -f "reopt.tpr" ]; then
        echo "    WARNING: grompp failed!"
        tail -5 grompp.log
    else
        echo "    ✓ reopt.tpr created"
    fi

    awk -f analyze.awk conf.gro
    cd "$OUTPUT_DIR"
done

echo ""

# ============================================================================
# Helper scripts
# ============================================================================

echo "Creating helper scripts..."

cat > submit_all.sh << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Submitting H_moved reoptimizations..."
for name in R_free T1_rest TH_rest E_free E_H_swap_free; do
    if [ -d "$name" ] && [ -f "$name/reopt.tpr" ]; then
        RESULT=$(sbatch "$name/run.slurm" 2>&1)
        echo "  $name: $RESULT"
    else
        echo "  $name: SKIPPED (no .tpr)"
    fi
done
echo "Monitor: squeue -u $USER"
EOF
chmod +x submit_all.sh

cat > check_status.sh << 'STATUSEOF'
#!/bin/bash
cd "$(dirname "$0")"
for name in R_free T1_rest TH_rest E_free E_H_swap_free; do
    [ -d "$name" ] || continue
    echo "== $name"
    if [ -f "$name/reopt.gro" ]; then
        grep -E "converged|Maximum force" "$name/reopt.log" 2>/dev/null | tail -2 | sed 's/^/   /'
        awk -f "$name/analyze.awk" "$name/reopt.gro"
    elif [ -f "$name/reopt.log" ]; then
        echo "   RUNNING"
    else
        echo "   PENDING"
    fi
done
STATUSEOF
chmod +x check_status.sh

echo "  ✓ submit_all.sh"
echo "  ✓ check_status.sh"

# ============================================================================
# Summary
# ============================================================================

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
printf "  %-16s %-32s %-6s\n" "Label" "Mode" "TPR"
echo "  ------------------------------------------------------"
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    mode=$(echo "$job"  | cut -d: -f2)
    rc1=$(echo "$job"   | cut -d: -f3)
    rc2=$(echo "$job"   | cut -d: -f4)
    if [ "$mode" = "rest" ]; then d="restrained (rc1=$rc1, rc2=$rc2)"; else d="free"; fi
    tpr="✗"
    [ -f "$OUTPUT_DIR/$label/reopt.tpr" ] && tpr="✓"
    printf "  %-16s %-32s %-6s\n" "$label" "$d" "$tpr"
done
echo ""
echo "  cd $OUTPUT_DIR"
echo "  ./submit_all.sh"
echo "  ./check_status.sh"
echo "============================================================"
