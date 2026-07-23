#!/bin/bash
#
# setup_free_reoptimization_R.sh
#
# Free (unconstrained) reoptimization of the R geometry.
# No pull restraints — finds the true minimum.
#
# Input:
#   R_pbe:   2_step_1_reopt/R_restr/reopt.gro      (PBE/DZVP restrained)
#   R_b3lyp: b3lyp_restrained/R_restr/reopt.gro (B3LYP/DZVP restrained)
#
# Output: free_R/
#   ├── R_pbe/    (free reopt at PBE/DZVP)
#   └── R_b3lyp/  (free reopt at B3LYP/DZVP+ADMM)
#
# v10 QM region, charge=-1, emtol=10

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
RUNS_DIR="${REACTION_DIR}"
# RUNS_DIR set in the anchor block above

QM_SELECTION_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/0_qm_selection"
PBE_REOPT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt"
B3LYP_REOPT_DIR="${REACTION_DIR}/2_qmmm_reoptimization/b3lyp_restrained"

TOP_FILE="$MOL/build/topol.top"
NDX_FILE="$QM_SELECTION_DIR/qm_index.ndx"
TPR_FILE="$MOL/production/step7_1.tpr"

OUTPUT_DIR="${REACTION_DIR}/2_qmmm_reoptimization/free_R"

# Source geometries
R_PBE_GRO="$PBE_REOPT_DIR/R_restr/reopt.gro"
R_B3LYP_GRO="$B3LYP_REOPT_DIR/R_restr/reopt.gro"

# CP2K inputs (reuse from restrained runs)
PBE_CP2K="$PBE_REOPT_DIR/cp2k_dzvp.inp"
B3LYP_CP2K="$B3LYP_REOPT_DIR/cp2k_b3lyp.inp"

# ============================================================================
# PARAMETERS
# ============================================================================

QM_CHARGE=-1
FREEZE_CUTOFF=0.5
QM_GROUP_NAME="QMatoms"
EMTOL=10
EMSTEP=0.0001
NSTEPS=30000
NSTXOUT=10
CPUS=32

# ============================================================================
# JOBS: LABEL:SOURCE_GRO:CP2K_INP:FUNCTIONAL
# ============================================================================

JOBS=(
    "R_pbe:$R_PBE_GRO:$PBE_CP2K:PBE/DZVP"
    "R_b3lyp:$R_B3LYP_GRO:$B3LYP_CP2K:B3LYP/DZVP+ADMM"
)

echo "============================================================"
echo "Free Reoptimization of R (v10b, emtol=$EMTOL)"
echo "============================================================"
echo ""
echo "  No pull restraints — true minimum"
echo "  QM region: v10, charge=$QM_CHARGE"
echo ""
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    src=$(echo "$job" | cut -d: -f2)
    func=$(echo "$job" | cut -d: -f4)
    echo "  $label: $func ← $(basename $src)"
done
echo ""
echo "  Output: $OUTPUT_DIR"
echo ""

# ============================================================================
# VALIDATE
# ============================================================================

echo "Checking inputs..."
MISSING=false
for f in "$TOP_FILE" "$NDX_FILE" "$TPR_FILE"; do
    [ ! -f "$f" ] && echo "  ERROR: $f" && MISSING=true || echo "  OK: $(basename $f)"
done
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    src=$(echo "$job" | cut -d: -f2)
    cp2k=$(echo "$job" | cut -d: -f3)
    [ ! -f "$src" ] && echo "  ERROR: $label source: $src" && MISSING=true || echo "  OK: $label GRO"
    [ ! -f "$cp2k" ] && echo "  ERROR: $label CP2K: $cp2k" && MISSING=true || echo "  OK: $label CP2K"
done
[ "$MISSING" = true ] && exit 1
echo ""

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

# ============================================================================
# Step 1: Frozen atom index
# ============================================================================

echo "Step 1: Generating frozen atom index..."

$GMX_CMD select \
    -f "$R_PBE_GRO" \
    -s "$TPR_FILE" \
    -n "$NDX_FILE" \
    -select "not same residue as within ${FREEZE_CUTOFF} of group \"${QM_GROUP_NAME}\"" \
    -on frozen_outer_raw.ndx

sed 's/\[.*\]/[ frozen_outer ]/' frozen_outer_raw.ndx > frozen_outer.ndx
rm frozen_outer_raw.ndx
N_FROZEN=$(grep -v "^\[" frozen_outer.ndx | wc -w)
echo "  Frozen atoms: $N_FROZEN"

cat "$NDX_FILE" frozen_outer.ndx > combined_index.ndx
COMBINED_NDX="$OUTPUT_DIR/combined_index.ndx"
echo "  Created: $COMBINED_NDX"
echo ""

# ============================================================================
# Step 2: Free MDP (no pull code)
# ============================================================================

echo "Step 2: Generating free MDP..."

cat > "$OUTPUT_DIR/reopt_free.mdp" << MDP_EOF
; Free reoptimization — no pull restraints, true minimum
; emtol=$EMTOL

integrator               = steep
emtol                    = ${EMTOL}
emstep                   = ${EMSTEP}
nsteps                   = ${NSTEPS}

nstlog                   = 1
nstcalcenergy            = 1
nstenergy                = 1
nstxout                  = ${NSTXOUT}
nstfout                  = ${NSTXOUT}
nstxout-compressed       = 0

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

; NO PULL CODE — free optimization

; QM/MM
qmmm-cp2k-active         = true
qmmm-cp2k-qmgroup        = QMatoms
qmmm-cp2k-qmmethod       = INPUT
qmmm-cp2k-qmcharge       = ${QM_CHARGE}
qmmm-cp2k-qmmultiplicity = 1
MDP_EOF
echo "  Created: reopt_free.mdp"
echo ""

# ============================================================================
# Step 3: Setup each job
# ============================================================================

echo "Step 3: Setting up jobs..."

for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    SRC_GRO=$(echo "$job" | cut -d: -f2)
    CP2K_SRC=$(echo "$job" | cut -d: -f3)
    FUNC=$(echo "$job" | cut -d: -f4)

    echo ""
    echo "  Setting up: $label ($FUNC)"

    WORK_DIR="$OUTPUT_DIR/$label"
    mkdir -p "$WORK_DIR/logs"

    cp "$SRC_GRO" "$WORK_DIR/conf.gro"
    cp "$CP2K_SRC" "$WORK_DIR/cp2k_opt.inp"
    cp "$OUTPUT_DIR/reopt_free.mdp" "$WORK_DIR/reopt.mdp"

    # SLURM
    cat > "$WORK_DIR/run.slurm" << SLURMEOF
#!/bin/bash
#SBATCH -J free_${label}
#SBATCH -p wolpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=0
#SBATCH -o ${WORK_DIR}/slurm_%j.out
#SBATCH -e ${WORK_DIR}/slurm_%j.err

echo "Free reoptimization: ${label} (${FUNC})"
echo "Host: \$(hostname), Start: \$(date)"

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

cd ${WORK_DIR}

gmx_mpi_d grompp \\
    -f reopt.mdp \\
    -c conf.gro \\
    -p ${TOP_FILE} \\
    -n ${COMBINED_NDX} \\
    -qmi cp2k_opt.inp \\
    -o reopt.tpr \\
    -maxwarn 5 2>&1

if [ ! -f reopt.tpr ]; then
    echo "ERROR: grompp failed"
    exit 1
fi

gmx_mpi_d mdrun \\
    -s reopt.tpr \\
    -o reopt.trr \\
    -c reopt.gro \\
    -e reopt.edr \\
    -g reopt.log \\
    -ntomp \${SLURM_CPUS_PER_TASK} 2>&1

echo "Done: \$(date)"
grep -E "converge|Fmax" reopt.log | tail -3

# Key distances
awk '
NR > 2 {
    rn = substr(\$0,1,5)+0; an = substr(\$0,11,5); gsub(/ /,"",an)
    x = substr(\$0,21,8)+0; y = substr(\$0,29,8)+0; z = substr(\$0,37,8)+0
    if (rn==381 && an=="ND1") { Nx=x; Ny=y; Nz=z }
    if (rn==383 && an=="HG1") { Hx=x; Hy=y; Hz=z }
    if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
    if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
}
END {
    printf "  Distances: N-H=%.3f  C-O=%.3f  O-H=%.3f  N-O=%.3f Å\\n", \\
        sqrt((Nx-Hx)^2+(Ny-Hy)^2+(Nz-Hz)^2)*10, \\
        sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \\
        sqrt((Ox-Hx)^2+(Oy-Hy)^2+(Oz-Hz)^2)*10, \\
        sqrt((Nx-Ox)^2+(Ny-Oy)^2+(Nz-Oz)^2)*10
}' reopt.gro
SLURMEOF
    chmod +x "$WORK_DIR/run.slurm"

    # grompp
    echo "    Running grompp..."
    cd "$WORK_DIR"
    $GMX_CMD grompp \
        -f reopt.mdp \
        -c conf.gro \
        -p "$TOP_FILE" \
        -n "$COMBINED_NDX" \
        -qmi cp2k_opt.inp \
        -o reopt.tpr \
        -maxwarn 5 > grompp.log 2>&1 || true

    if [ ! -f "reopt.tpr" ]; then
        echo "    WARNING: grompp failed!"
        tail -5 grompp.log
    else
        echo "    ✓ reopt.tpr created"
    fi

    # Starting distances
    awk '
    NR > 2 {
        rn = substr($0,1,5)+0; an = substr($0,11,5); gsub(/ /,"",an)
        x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
        if (rn==381 && an=="ND1") { Nx=x; Ny=y; Nz=z }
        if (rn==383 && an=="HG1") { Hx=x; Hy=y; Hz=z }
        if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
        if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
    }
    END {
        printf "    Start: N-H=%.3f  C-O=%.3f  O-H=%.3f  N-O=%.3f Å\n", \
            sqrt((Nx-Hx)^2+(Ny-Hy)^2+(Nz-Hz)^2)*10, \
            sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \
            sqrt((Ox-Hx)^2+(Oy-Hy)^2+(Oz-Hz)^2)*10, \
            sqrt((Nx-Ox)^2+(Ny-Oy)^2+(Nz-Oz)^2)*10
    }' conf.gro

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
echo "Submitting free reoptimization..."
for name in R_pbe R_b3lyp; do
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
# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs
cd "$(dirname "$0")"

echo "Free Reoptimization Status (R, v10b)"
printf "%-10s %-12s %-10s\n" "Point" "Status" "Fmax"
echo "------------------------------------"
for name in R_pbe R_b3lyp; do
    [ -d "$name" ] || continue
    STATUS="PENDING"; FMAX="---"
    if [ -f "$name/reopt.gro" ]; then
        FMAX=$(grep "Maximum force" "$name/reopt.log" 2>/dev/null | tail -1 | awk '{printf "%.1f", $4}')
        if grep -q "converged to Fmax" "$name/reopt.log" 2>/dev/null; then
            STATUS="CONVERGED"
        else
            STATUS="COMPLETED"
        fi
    elif [ -f "$name/reopt.log" ]; then
        grep -q "Fatal error" "$name/reopt.log" && STATUS="FAILED" || STATUS="RUNNING"
    fi
    printf "%-10s %-12s %-10s\n" "$name" "$STATUS" "$FMAX"
done
STATUSEOF
chmod +x check_status.sh

cat > analyze_results.sh << 'ANALYSISEOF'
#!/bin/bash
# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs
cd "$(dirname "$0")"
GMX="gmx_mpi_d"

echo "============================================================"
echo "Free Reoptimization Results (R, v10b)"
echo "============================================================"
echo ""

for name in R_pbe R_b3lyp; do
    [ -d "$name" ] && [ -f "$name/reopt.edr" ] || continue
    echo "--- $name ---"

    cd "$name"
    TMP=$(mktemp /tmp/energy_XXXXXX.xvg)
    echo "14 13 12 0" | $GMX energy -f reopt.edr -o "$TMP" 2>/dev/null
    LAST=$(grep -v "^[#@]" "$TMP" | tail -1)
    PULL=$(echo "$LAST" | awk '{print $2}')
    QM=$(echo "$LAST" | awk '{print $3}')
    POT=$(echo "$LAST" | awk '{print $4}')
    rm -f "$TMP"

    printf "  Potential: %14.2f kJ/mol\n" "$POT"
    printf "  QM:        %14.2f kJ/mol\n" "$QM"
    printf "  Pull:      %14.2f kJ/mol (should be ~0)\n" "$PULL"

    grep -E "converge|Fmax" reopt.log | tail -2 | sed 's/^/  /'

    echo "  Distances (after free opt):"
    awk '
    NR > 2 {
        rn = substr($0,1,5)+0; an = substr($0,11,5); gsub(/ /,"",an)
        x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
        if (rn==381 && an=="ND1") { Nx=x; Ny=y; Nz=z }
        if (rn==383 && an=="HG1") { Hx=x; Hy=y; Hz=z }
        if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
        if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
    }
    END {
        printf "    N-H=%.3f  C-O=%.3f  O-H=%.3f  N-O=%.3f Å\n", \
            sqrt((Nx-Hx)^2+(Ny-Hy)^2+(Nz-Hz)^2)*10, \
            sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \
            sqrt((Ox-Hx)^2+(Oy-Hy)^2+(Oz-Hz)^2)*10, \
            sqrt((Nx-Ox)^2+(Ny-Oy)^2+(Nz-Oz)^2)*10
    }' reopt.gro

    cd ..
    echo ""
done

echo "Key question: did N-H and C-O distances change significantly"
echo "from the restrained values (N-H=2.4, C-O=3.8 Å)?"
echo "If they stayed similar → R geometry is a true minimum."
echo "If they moved → restrained R was not at a minimum."
echo "============================================================"
ANALYSISEOF
chmod +x analyze_results.sh

echo "  ✓ submit_all.sh"
echo "  ✓ check_status.sh"
echo "  ✓ analyze_results.sh"

# ============================================================================
# Summary
# ============================================================================

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "  Output: $OUTPUT_DIR"
echo ""
printf "  %-10s %-20s %-10s\n" "Label" "Functional" "TPR"
echo "  ------------------------------------------"
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    func=$(echo "$job" | cut -d: -f4)
    tpr="✗"
    [ -f "$OUTPUT_DIR/$label/reopt.tpr" ] && tpr="✓"
    printf "  %-10s %-20s %-10s\n" "$label" "$func" "$tpr"
done
echo ""
echo "  emtol:  $EMTOL (no pull → should actually converge!)"
echo "  nsteps: $NSTEPS"
echo ""
echo "  cd $OUTPUT_DIR"
echo "  ./submit_all.sh"
echo "  ./check_status.sh"
echo "  ./analyze_results.sh"
echo "============================================================"
