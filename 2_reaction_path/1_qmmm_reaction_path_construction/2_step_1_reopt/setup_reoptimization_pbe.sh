#!/bin/bash
#
# 04_setup_reoptimization_dzvp_v10.sh
#
# Restrained reoptimization at PBE/DZVP level (true QM/MM via GROMACS+CP2K)
# v10 QM region (GLU:213 + corridor waters), charge=-1
#
# Restrained only — pins rc1 (N-H) and rc2 (C-O) at PES scan values
# while the MM environment and non-restrained QM atoms relax.
# This gives properly comparable energies across R, TS, T1.
#
# emtol=10 (very tight), nsteps=30000
#
# Restrained PBE/DZVP reoptimization of the step-1 stationary points R and T1:
#   R:  rc1=0.240, rc2=0.380
#   T1: rc1=0.100, rc2=0.140

set -e

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

GMX_CMD="gmx_mpi_d"
PYTHON="${PYTHON:-python3}"

# ============================================================================
# PATH CONFIGURATION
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
PES_SCAN_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/1_step_1_scan"

GRO_FILE="$QM_SELECTION_DIR/reactant.gro"
TOP_FILE="$MOL/build/topol.top"
NDX_FILE="$QM_SELECTION_DIR/qm_index.ndx"
TPR_FILE="$MOL/production/step7_1.tpr"

WATER_O_FILE="$QM_SELECTION_DIR/water_oxygen_indices.txt"
WATER_H_FILE="$QM_SELECTION_DIR/water_hydrogen_indices.txt"

OUTPUT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt"

# SCRIPT_DIR / HELPERS set in the anchor block above
SLURM_TEMPLATE="${HELPERS}/pes_scan_template.sh"
CP2K_GENERATOR="${HELPERS}/generate_cp2k_qmkinds.py"
CP2K_LINK_GENERATOR="${HELPERS}/generate_cp2k_links.py"

# ============================================================================
# QM/MM PARAMETERS
# ============================================================================

QM_CHARGE=-1
FREEZE_CUTOFF=0.5
QM_GROUP_NAME="QMatoms"

# ============================================================================
# OPTIMIZATION PARAMETERS
# ============================================================================

EMTOL=10        # very tight (v10 scan used 200)
EMSTEP=0.0001    # nm (same as v9)
NSTEPS=30000     # Extra room for tight convergence
NSTXOUT=10
PULL_K=250000    # kJ/mol/nm² (same as PES scan)

# ============================================================================
# GEOMETRIES (restrained reoptimization: R, T1)
# ============================================================================

GEOMETRIES=(
    "R_restr:0.240:0.380:restr"
    "T1_restr:0.100:0.140:restr"
)

# ============================================================================
# MAIN
# ============================================================================

echo "============================================================"
echo "Restrained Reoptimization Setup (PBE/DZVP v10, emtol=10)"
echo "============================================================"
echo ""
echo "  QM region:    v10 (GLU:213 + corridor waters)"
echo "  QM charge:    $QM_CHARGE"
echo "  Functional:   PBE/DZVP (same as PES scan)"
echo "  emtol:        $EMTOL kJ/mol/nm (very tight)"
echo "  nsteps:       $NSTEPS"
echo "  Pull k:       $PULL_K kJ/mol/nm²"
echo ""
echo "  Geometries (restrained only):"
for geom in "${GEOMETRIES[@]}"; do
    dirname=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)
    echo "    $dirname: rc1=$rc1 rc2=$rc2"
done
echo ""

# ============================================================================
# Check prerequisites
# ============================================================================

echo "Checking input files..."
MISSING=false

for f in "$TOP_FILE" "$NDX_FILE" "$TPR_FILE" "$WATER_O_FILE" "$WATER_H_FILE" \
         "$SLURM_TEMPLATE" "$CP2K_GENERATOR" "$CP2K_LINK_GENERATOR"; do
    if [ ! -f "$f" ]; then
        echo "  ERROR: Not found: $f"
        MISSING=true
    else
        echo "  OK: $(basename $f)"
    fi
done

[ ! -d "$PES_SCAN_DIR" ] && echo "  ERROR: PES scan dir: $PES_SCAN_DIR" && MISSING=true \
    || echo "  OK: PES scan dir"

# Check source geometries exist
for geom in "${GEOMETRIES[@]}"; do
    dirname=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)
    SRC="$PES_SCAN_DIR/rc1_${rc1}_rc2_${rc2}/pes.gro"
    if [ ! -f "$SRC" ]; then
        echo "  ERROR: Source geometry for $dirname: $SRC"
        MISSING=true
    else
        echo "  OK: $dirname → rc1_${rc1}_rc2_${rc2}"
    fi
done

[ "$MISSING" = true ] && exit 1
echo ""

# Verify pull groups
echo "Verifying pull groups..."
for group in "His381_ND1" "Thr383_HG1" "Thr383_OG1" "Leu382_C"; do
    grep -q "\[ $group \]" "$NDX_FILE" && echo "  OK: $group" \
        || { echo "  ERROR: Missing: $group"; exit 1; }
done
echo ""

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

# ============================================================================
# Step 1: Frozen atoms + combined index
# ============================================================================

echo "Step 1: Generating frozen atom index..."

$GMX_CMD select \
    -f "$GRO_FILE" \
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
# Step 2: CP2K input
# ============================================================================

echo "Step 2: Generating CP2K input (PBE/DZVP)..."

# Try to copy from PES scan first (already has QM_KIND + LINK)
REF_RC1="0.240"; REF_RC2="0.380"
PES_CP2K="$PES_SCAN_DIR/rc1_${REF_RC1}_rc2_${REF_RC2}/cp2k_opt.inp"

if [ -f "$PES_CP2K" ]; then
    cp "$PES_CP2K" "$OUTPUT_DIR/cp2k_dzvp.inp"
    echo "  Copied from PES scan (has QM_KIND + LINK)"
else
    echo "  PES scan CP2K not found, generating from scratch..."

    # Use the v9 CP2K template (should be in SCRIPT_DIR)
    CP2K_TEMPLATE="${HELPERS}/cp2k_dzvp_template.inp"
    if [ ! -f "$CP2K_TEMPLATE" ]; then
        echo "  ERROR: CP2K template not found: $CP2K_TEMPLATE"
        exit 1
    fi

    # Need a reference GRO for QM_KIND generation
    REF_GRO="$PES_SCAN_DIR/rc1_${REF_RC1}_rc2_${REF_RC2}/pes.gro"
    [ ! -f "$REF_GRO" ] && REF_GRO="$GRO_FILE"

    # Patch charge in template
    sed "s/CHARGE 0/CHARGE ${QM_CHARGE}/" "$CP2K_TEMPLATE" > "$OUTPUT_DIR/cp2k_template_patched.inp"

    $PYTHON "$CP2K_GENERATOR" \
        --gro "$REF_GRO" --ndx "$NDX_FILE" --qm-group "$QM_GROUP_NAME" \
        --water-o "$WATER_O_FILE" --water-h "$WATER_H_FILE" \
        --template "$OUTPUT_DIR/cp2k_template_patched.inp" \
        --output "$OUTPUT_DIR/cp2k_intermediate.inp"

    LINK_ARGS=""
    TOP_DIR=$(dirname "$TOP_FILE")
    [ -d "$TOP_DIR" ] && LINK_ARGS="$LINK_ARGS --top-include-dir $TOP_DIR"
    [ -d "$TOP_DIR/toppar" ] && LINK_ARGS="$LINK_ARGS --top-include-dir $TOP_DIR/toppar"

    $PYTHON "$CP2K_LINK_GENERATOR" \
        --gro "$REF_GRO" --top "$TOP_FILE" --ndx "$NDX_FILE" --qm-group "$QM_GROUP_NAME" \
        --template "$OUTPUT_DIR/cp2k_intermediate.inp" \
        --output "$OUTPUT_DIR/cp2k_dzvp.inp" $LINK_ARGS

    rm -f "$OUTPUT_DIR/cp2k_intermediate.inp" "$OUTPUT_DIR/cp2k_template_patched.inp"
fi

if [ -f "$OUTPUT_DIR/cp2k_dzvp.inp" ]; then
    N_LINKS=$(grep -c "&LINK" "$OUTPUT_DIR/cp2k_dzvp.inp" || echo 0)
    N_LINKS=$((N_LINKS / 2))
    echo "  Created: cp2k_dzvp.inp ($N_LINKS link atoms)"
    # Verify charge
    if grep -q "CHARGE ${QM_CHARGE}" "$OUTPUT_DIR/cp2k_dzvp.inp"; then
        echo "  Verified: QM charge = $QM_CHARGE"
    else
        echo "  WARNING: QM charge mismatch! Patching..."
        sed -i "s/CHARGE .*/CHARGE ${QM_CHARGE}/" "$OUTPUT_DIR/cp2k_dzvp.inp"
    fi
else
    echo "  ERROR: CP2K input generation failed!"
    exit 1
fi
echo ""

# ============================================================================
# Step 3: Restrained MDP template
# ============================================================================

echo "Step 3: Generating restrained MDP template..."

cat > "$OUTPUT_DIR/reopt_restr_template.mdp" << MDP_EOF
; Restrained reoptimization MDP - v10b (PBE/DZVP, emtol=10)
; Pull restraints pin rc1 (N-H) and rc2 (C-O)
; while MM environment relaxes freely.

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

; ============================================================================
; PULL CODE — pin reaction coordinates
; ============================================================================
pull                     = yes
pull-nstxout             = ${NSTXOUT}
pull-nstfout             = ${NSTXOUT}
pull-ngroups             = 4
pull-ncoords             = 2

pull-group1-name         = His381_ND1
pull-group2-name         = Thr383_HG1
pull-group3-name         = Thr383_OG1
pull-group4-name         = Leu382_C

; RC1: N-H distance
pull-coord1-type         = umbrella
pull-coord1-geometry     = distance
pull-coord1-dim          = Y Y Y
pull-coord1-groups       = 1 2
pull-coord1-k            = ${PULL_K}
pull-coord1-init         = __RC1__
pull-coord1-start        = no
pull-coord1-rate         = 0

; RC2: C-O distance
pull-coord2-type         = umbrella
pull-coord2-geometry     = distance
pull-coord2-dim          = Y Y Y
pull-coord2-groups       = 4 3
pull-coord2-k            = ${PULL_K}
pull-coord2-init         = __RC2__
pull-coord2-start        = no
pull-coord2-rate         = 0

; QM/MM
qmmm-cp2k-active         = true
qmmm-cp2k-qmgroup        = QMatoms
qmmm-cp2k-qmmethod       = INPUT
qmmm-cp2k-qmcharge       = ${QM_CHARGE}
qmmm-cp2k-qmmultiplicity = 1
MDP_EOF
echo "  Created: reopt_restr_template.mdp"
echo ""

# ============================================================================
# Step 4: Setup each geometry
# ============================================================================

echo "Step 4: Setting up ${#GEOMETRIES[@]} restrained optimizations..."

for geom in "${GEOMETRIES[@]}"; do
    dirname=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)

    SRC_GRO="$PES_SCAN_DIR/rc1_${rc1}_rc2_${rc2}/pes.gro"

    echo ""
    echo "  Setting up: $dirname (rc1=$rc1 rc2=$rc2)"

    WORK_DIR="$OUTPUT_DIR/$dirname"
    mkdir -p "$WORK_DIR/logs"

    # Copy geometry + CP2K input
    cp "$SRC_GRO" "$WORK_DIR/conf.gro"
    cp "$OUTPUT_DIR/cp2k_dzvp.inp" "$WORK_DIR/cp2k_opt.inp"

    # Generate MDP with rc1/rc2 substituted
    sed -e "s|__RC1__|${rc1}|g" \
        -e "s|__RC2__|${rc2}|g" \
        "$OUTPUT_DIR/reopt_restr_template.mdp" > "$WORK_DIR/reopt.mdp"

    # Generate SLURM script in two stages:
    # Stage 1: substitute all placeholders EXCEPT __INPUT_GRO__
    #          (use a safe placeholder that won't match pes.gro)
    RC1_A=$(echo "$rc1 * 10" | bc)
    RC2_A=$(echo "$rc2 * 10" | bc)

    sed -e "s|__JOB_NAME__|dv10_${dirname}|g" \
        -e "s|__WORK_DIR__|${WORK_DIR}|g" \
        -e "s|__RC1__|${rc1}|g" -e "s|__RC2__|${rc2}|g" \
        -e "s|__RC1_A__|${RC1_A}|g" -e "s|__RC2_A__|${RC2_A}|g" \
        -e "s|__WAVE__|0|g" \
        -e "s|__INPUT_GRO__|SAFE_INPUT_GRO_PLACEHOLDER|g" \
        -e "s|__INPUT_SOURCE__|PES_scan|g" \
        -e "s|__TOPOL__|${TOP_FILE}|g" \
        -e "s|__INDEX__|${COMBINED_NDX}|g" \
        "$SLURM_TEMPLATE" > "$WORK_DIR/run.slurm"

    # Stage 2: rename output files pes.* → reopt.*
    #          (safe because INPUT_GRO is still a placeholder, not a real path)
    sed -i 's/pes\.mdp/reopt.mdp/g' "$WORK_DIR/run.slurm"
    sed -i 's/pes\.tpr/reopt.tpr/g' "$WORK_DIR/run.slurm"
    sed -i 's/-deffnm pes/-deffnm reopt/g' "$WORK_DIR/run.slurm"
    sed -i 's/pes\.gro/reopt.gro/g' "$WORK_DIR/run.slurm"
    sed -i 's/pes\.log/reopt.log/g' "$WORK_DIR/run.slurm"
    sed -i 's/pes\.edr/reopt.edr/g' "$WORK_DIR/run.slurm"
    sed -i 's/pes_cp2k/reopt_cp2k/g' "$WORK_DIR/run.slurm"

    # Stage 3: now substitute the real INPUT_GRO path
    sed -i "s|SAFE_INPUT_GRO_PLACEHOLDER|${SRC_GRO}|g" "$WORK_DIR/run.slurm"

    chmod +x "$WORK_DIR/run.slurm"

    # Run grompp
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
        tail -10 grompp.log
    else
        echo "    ✓ reopt.tpr created"
    fi

    # Show starting distances
    awk '
    NR > 2 {
        rn = substr($0,1,5)+0
        an = substr($0,11,5); gsub(/ /,"",an)
        x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
        if (rn==381 && an=="ND1") { Nx=x; Ny=y; Nz=z }
        if (rn==383 && an=="HG1") { Hx=x; Hy=y; Hz=z }
        if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
        if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
    }
    END {
        printf "    Distances: N-H=%.3f  C-O=%.3f  O-H=%.3f  N-O=%.3f Å\n", \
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
echo "Submitting restrained reoptimization (PBE/DZVP v10, emtol=100)..."
for name in R_restr T1_restr; do
    if [ -d "$name" ] && [ -f "$name/reopt.tpr" ]; then
        RESULT=$(sbatch "$name/run.slurm" 2>&1)
        echo "  $name: $RESULT"
    else
        echo "  $name: SKIPPED (no .tpr)"
    fi
done
echo ""
echo "Monitor: squeue -u $USER"
EOF
chmod +x submit_all.sh

cat > check_status.sh << 'STATUSEOF'
#!/bin/bash
# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

cd "$(dirname "$0")"
echo "Reoptimization Status (PBE/DZVP v10, emtol=100)"
printf "%-12s %18s %8s %12s\n" "Point" "Energy(kJ/mol)" "Steps" "Status"
echo "-------------------------------------------------------------"

for name in R_restr T1_restr; do
    [ -d "$name" ] || continue
    ENERGY="---"; STEPS="---"; STATUS="PENDING"

    if [ -f "$name/reopt.edr" ]; then
        TMP=$(mktemp /tmp/energy_XXXXXX.xvg)
        echo "Potential" | gmx_mpi_d energy -f "$name/reopt.edr" -o "$TMP" 2>/dev/null
        ENERGY=$(grep -v "^[#@]" "$TMP" | tail -1 | awk '{printf "%.2f", $2}')
        STEPS=$(grep -v "^[#@]" "$TMP" | wc -l)
        rm -f "$TMP"

        if grep -q "converged to Fmax" "$name/reopt.log" 2>/dev/null; then
            STATUS="CONVERGED"
        elif grep -q "Fatal error" "$name/reopt.log" 2>/dev/null; then
            STATUS="FAILED"
        else
            STATUS="COMPLETED"
        fi
    elif [ -f "$name/reopt.log" ]; then
        grep -q "Fatal error" "$name/reopt.log" 2>/dev/null && STATUS="FAILED" || STATUS="RUNNING"
    fi

    printf "%-12s %18s %8s %12s\n" "$name" "$ENERGY" "$STEPS" "$STATUS"
done
echo "-------------------------------------------------------------"
STATUSEOF
chmod +x check_status.sh

cat > analyze_results.sh << 'ANALYSISEOF'
#!/bin/bash
# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

cd "$(dirname "$0")"
GMX="gmx_mpi_d"

echo "============================================================"
echo "Restrained Reoptimization Results (PBE/DZVP v10, emtol=100)"
echo "============================================================"
echo ""

declare -A ENERGIES
declare -A CP2K_ENERGIES

for name in R_restr T1_restr; do
    [ -d "$name" ] && [ -f "$name/reopt.edr" ] || continue
    cd "$name"
    TMP=$(mktemp /tmp/energy_XXXXXX.xvg)
    echo "Potential" | $GMX energy -f reopt.edr -o "$TMP" 2>/dev/null
    ENERGIES[$name]=$(grep -v "^[#@]" "$TMP" | tail -1 | awk '{print $2}')
    rm -f "$TMP"

    for f in reopt_cp2k.out pes_cp2k.out; do
        [ -f "$f" ] || continue
        CP2K_E=$(grep "Total FORCE_EVAL ( QMMM )" "$f" | tail -1 | awk '{print $NF}')
        [ -n "$CP2K_E" ] && CP2K_ENERGIES[$name]="$CP2K_E"
        break
    done
    cd ..
done

printf "%-12s %18s %18s %18s\n" "Point" "GROMACS(kJ/mol)" "CP2K(Ha)" "CP2K(kcal/mol)"
echo "------------------------------------------------------------------------"
for name in R_restr T1_restr; do
    E="${ENERGIES[$name]}"
    CE="${CP2K_ENERGIES[$name]}"
    CE_kcal=""
    [ -n "$CE" ] && CE_kcal=$(echo "$CE * 627.509" | bc -l)
    printf "%-12s %18s %18s %18s\n" "$name" "${E:-N/A}" "${CE:-N/A}" \
        "$([ -n "$CE_kcal" ] && printf '%.2f' $CE_kcal || echo 'N/A')"
done

echo ""

# Relative energies
CE_R="${CP2K_ENERGIES[R_restr]}"
CE_T1="${CP2K_ENERGIES[T1_restr]}"

if [ -n "$CE_R" ]; then
    echo "Relative CP2K Energies (vs R_restr):"
    for name in R_restr T1_restr; do
        CE="${CP2K_ENERGIES[$name]}"
        [ -n "$CE" ] && printf "  %-12s %+.2f kcal/mol\n" "$name" "$(echo "($CE - $CE_R) * 627.509" | bc -l)"
    done
    echo ""

    [ -n "$CE_T1" ] && printf "Reaction energy  (R → T1):   %8.2f kcal/mol\n" "$(echo "($CE_T1 - $CE_R) * 627.509" | bc -l)"
fi

# Save CSV
OUTFILE="reopt_energies.csv"
echo "point,gromacs_kJmol,cp2k_Ha,cp2k_kcalmol" > $OUTFILE
for name in R_restr T1_restr; do
    E="${ENERGIES[$name]}"; CE="${CP2K_ENERGIES[$name]}"
    [ -n "$E" ] && printf "%s,%.2f,%s,%s\n" "$name" "$E" "${CE:-N/A}" \
        "$([ -n "$CE" ] && printf '%.4f' $(echo "$CE * 627.509" | bc -l) || echo 'N/A')" >> $OUTFILE
done
echo ""
echo "Saved: $OUTFILE"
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
echo "Setup Complete! (PBE/DZVP v10, emtol=100)"
echo "============================================================"
echo ""
echo "Output: $OUTPUT_DIR"
echo ""
printf "  %-12s %-10s %-10s %s\n" "Directory" "rc1(nm)" "rc2(nm)" "Status"
echo "  -----------------------------------------------"
for geom in "${GEOMETRIES[@]}"; do
    dirname=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)
    tpr_status="✗"
    [ -f "$OUTPUT_DIR/$dirname/reopt.tpr" ] && tpr_status="✓"
    printf "  %-12s %-10s %-10s %s\n" "$dirname" "$rc1" "$rc2" "$tpr_status"
done
echo ""
echo "Parameters:"
echo "  emtol:   $EMTOL kJ/mol/nm (very tight!)"
echo "  nsteps:  $NSTEPS"
echo "  pull k:  $PULL_K kJ/mol/nm²"
echo ""
echo "NOTE: emtol=100 is very tight. If jobs don't converge"
echo "      (status shows COMPLETED but not CONVERGED), check"
echo "      if the energy is still decreasing at the last step."
echo "      Consider relaxing to emtol=200 if needed."
echo ""
echo "NEXT:"
echo "  cd $OUTPUT_DIR"
echo "  ./submit_all.sh"
echo "  ./check_status.sh"
echo "  ./analyze_results.sh"
echo "============================================================"
