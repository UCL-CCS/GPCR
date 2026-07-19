#!/bin/bash
#
# setup_free_reoptimization_E.sh
#
# Free (unconstrained) reoptimization of the ester intermediate E.
# No pull restraints — tests if N-C ≈ 2.8 Å is a true minimum.
#
# Input (2 starting points × 2 functionals = 4 jobs):
#   E_nc28_pbe:   4_step_3_scan/nc_2.8/pes.gro  (PBE/DZVP)
#   E_nc28_b3lyp: same geometry, B3LYP/DZVP+ADMM
#   E_nc26_pbe:   4_step_3_scan/nc_2.6/pes.gro  (PBE/DZVP)
#   E_nc26_b3lyp: same geometry, B3LYP/DZVP+ADMM
#
# Output: free_E/
#   ├── E_nc28_pbe/
#   ├── E_nc28_b3lyp/
#   ├── E_nc26_pbe/
#   └── E_nc26_b3lyp/
#
# v10 QM region, charge=-1, emtol=10
#
# Key diagnostic: if N-C stays near 2.8 Å → E is a genuine ester intermediate
#                 if N-C collapses to ~1.5 → ring closes, not stable
#                 if nc_2.6 relaxes to ~2.8 → confirms the basin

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
STEP3_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/4_step_3_scan"
B3LYP_REOPT_DIR="${REACTION_DIR}/2_qmmm_reoptimization/b3lyp_restrained"

TOP_FILE="$MOL/build/topol.top"
NDX_FILE="$QM_SELECTION_DIR/qm_index.ndx"
TPR_FILE="$MOL/production/step7_1.tpr"

OUTPUT_DIR="${REACTION_DIR}/2_qmmm_reoptimization/free_E"

# Source geometries (two starting points to bracket the minimum)
E_NC28_GRO="$STEP3_DIR/nc_2.8/pes.gro"
E_NC26_GRO="$STEP3_DIR/nc_2.6/pes.gro"

# CP2K inputs
PBE_CP2K="$STEP3_DIR/nc_2.8/pes_cp2k.inp"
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
    "E_nc28_pbe:$E_NC28_GRO:$PBE_CP2K:PBE/DZVP"
    "E_nc28_b3lyp:$E_NC28_GRO:$B3LYP_CP2K:B3LYP/DZVP+ADMM"
    "E_nc26_pbe:$E_NC26_GRO:$PBE_CP2K:PBE/DZVP"
    "E_nc26_b3lyp:$E_NC26_GRO:$B3LYP_CP2K:B3LYP/DZVP+ADMM"
)

echo "============================================================"
echo "Free Reoptimization of E (v10b, emtol=$EMTOL)"
echo "============================================================"
echo ""
echo "  No pull restraints — tests if ester intermediate is a true minimum"
echo "  QM region: v10, charge=$QM_CHARGE"
echo ""
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    src=$(echo "$job" | cut -d: -f2)
    func=$(echo "$job" | cut -d: -f4)
    echo "  $label: $func ← $(basename $(dirname $src))/$(basename $src)"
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
    -f "$E_NC28_GRO" \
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

# Key distances (E-specific: N-C, C-OG1, C=O, ND1-HG1)
awk '
NR > 2 {
    rn = substr(\$0,1,5)+0; an = substr(\$0,11,5); gsub(/ /,"",an)
    x = substr(\$0,21,8)+0; y = substr(\$0,29,8)+0; z = substr(\$0,37,8)+0
    if (rn==383 && an=="N")   { Nx=x; Ny=y; Nz=z }
    if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
    if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
    if (rn==382 && an=="O")   { COx=x; COy=y; COz=z }
    if (rn==381 && an=="ND1") { Hx=x; Hy=y; Hz=z }
    if (rn==383 && an=="HG1") { HGx=x; HGy=y; HGz=z }
}
END {
    nc = sqrt((Nx-Cx)^2+(Ny-Cy)^2+(Nz-Cz)^2)*10
    printf "  Distances: N-C=%.3f  C-OG1=%.3f  C=O=%.3f  ND1-HG1=%.3f Å\\n", \\
        nc, \\
        sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \\
        sqrt((Cx-COx)^2+(Cy-COy)^2+(Cz-COz)^2)*10, \\
        sqrt((Hx-HGx)^2+(Hy-HGy)^2+(Hz-HGz)^2)*10
    if (nc < 1.8) printf "  → Ring CLOSED (not a minimum)\\n"
    else if (nc < 3.5) printf "  → Ester intermediate STABLE (N-C=%.2f Å)\\n", nc
    else printf "  → Dissociated\\n"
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
        if (rn==383 && an=="N")   { Nx=x; Ny=y; Nz=z }
        if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
        if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
        if (rn==382 && an=="O")   { COx=x; COy=y; COz=z }
        if (rn==381 && an=="ND1") { Hx=x; Hy=y; Hz=z }
        if (rn==383 && an=="HG1") { HGx=x; HGy=y; HGz=z }
    }
    END {
        printf "    Start: N-C=%.3f  C-OG1=%.3f  C=O=%.3f  ND1-HG1=%.3f Å\n", \
            sqrt((Nx-Cx)^2+(Ny-Cy)^2+(Nz-Cz)^2)*10, \
            sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \
            sqrt((Cx-COx)^2+(Cy-COy)^2+(Cz-COz)^2)*10, \
            sqrt((Hx-HGx)^2+(Hy-HGy)^2+(Hz-HGz)^2)*10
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
echo "Submitting free reoptimization (E)..."
for name in E_nc28_pbe E_nc28_b3lyp E_nc26_pbe E_nc26_b3lyp; do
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

echo "Free Reoptimization Status (E, v10b)"
printf "%-15s %-12s %-10s\n" "Point" "Status" "Fmax"
echo "---------------------------------------"
for name in E_nc28_pbe E_nc28_b3lyp E_nc26_pbe E_nc26_b3lyp; do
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
    printf "%-15s %-12s %-10s\n" "$name" "$STATUS" "$FMAX"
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
echo "Free Reoptimization Results (E, v10b)"
echo "============================================================"
echo ""

for name in E_nc28_pbe E_nc28_b3lyp E_nc26_pbe E_nc26_b3lyp; do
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

    echo "  Starting distances:"
    awk '
    NR > 2 {
        rn = substr($0,1,5)+0; an = substr($0,11,5); gsub(/ /,"",an)
        x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
        if (rn==383 && an=="N")   { Nx=x; Ny=y; Nz=z }
        if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
        if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
        if (rn==382 && an=="O")   { COx=x; COy=y; COz=z }
        if (rn==381 && an=="ND1") { Hx=x; Hy=y; Hz=z }
        if (rn==383 && an=="HG1") { HGx=x; HGy=y; HGz=z }
    }
    END {
        printf "    N-C=%.3f  C-OG1=%.3f  C=O=%.3f  ND1-HG1=%.3f Å\n", \
            sqrt((Nx-Cx)^2+(Ny-Cy)^2+(Nz-Cz)^2)*10, \
            sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \
            sqrt((Cx-COx)^2+(Cy-COy)^2+(Cz-COz)^2)*10, \
            sqrt((Hx-HGx)^2+(Hy-HGy)^2+(Hz-HGz)^2)*10
    }' conf.gro

    echo "  Final distances:"
    awk '
    NR > 2 {
        rn = substr($0,1,5)+0; an = substr($0,11,5); gsub(/ /,"",an)
        x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
        if (rn==383 && an=="N")   { Nx=x; Ny=y; Nz=z }
        if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
        if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
        if (rn==382 && an=="O")   { COx=x; COy=y; COz=z }
        if (rn==381 && an=="ND1") { Hx=x; Hy=y; Hz=z }
        if (rn==383 && an=="HG1") { HGx=x; HGy=y; HGz=z }
    }
    END {
        nc = sqrt((Nx-Cx)^2+(Ny-Cy)^2+(Nz-Cz)^2)*10
        printf "    N-C=%.3f  C-OG1=%.3f  C=O=%.3f  ND1-HG1=%.3f Å\n", \
            nc, \
            sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10, \
            sqrt((Cx-COx)^2+(Cy-COy)^2+(Cz-COz)^2)*10, \
            sqrt((Hx-HGx)^2+(Hy-HGy)^2+(Hz-HGz)^2)*10
        if (nc < 1.8) printf "    → Ring CLOSED (not a minimum)\n"
        else if (nc < 3.5) printf "    → Ester intermediate STABLE (N-C=%.2f Å)\n", nc
        else printf "    → Dissociated\n"
    }' reopt.gro

    cd ..
    echo ""
done

echo "Key diagnostic:"
echo "  N-C ≈ 2.8 and stays → E is a genuine ester intermediate"
echo "  N-C → 1.5 → ring closes, E not stable at this level"
echo "  nc_2.6 relaxes to nc_2.8 → confirms the basin"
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
printf "  %-15s %-20s %-10s\n" "Label" "Functional" "TPR"
echo "  ------------------------------------------------"
for job in "${JOBS[@]}"; do
    label=$(echo "$job" | cut -d: -f1)
    func=$(echo "$job" | cut -d: -f4)
    tpr="✗"
    [ -f "$OUTPUT_DIR/$label/reopt.tpr" ] && tpr="✓"
    printf "  %-15s %-20s %-10s\n" "$label" "$func" "$tpr"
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
