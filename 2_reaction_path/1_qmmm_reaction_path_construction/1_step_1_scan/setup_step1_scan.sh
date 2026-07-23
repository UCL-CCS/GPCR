#!/bin/bash
#
# setup_step1_scan.sh
#
# Relaxed PES scan with v10 QM region (v9 convergence + GLU:213)
#
# v10 changes from v9:
#   - QM region from 0_qm_selection (~140+ atoms, includes GLU:213)
#   - QM charge: -1 (deprotonated GLU:213)
#   - Corridor waters between GLU:213 and GPS
#   - Same convergence as v9 (emtol=500, EPS_SCF=1e-7)
#   - Same grid as v9 (0.02 nm steps)
#
# Reaction coordinates (unchanged):
#   rc1: N-H (His381:ND1 - Thr383:HG1) — proton transfer
#   rc2: C-O (Leu382:C - Thr383:OG1)   — nucleophilic attack

set -e

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

GMX_CMD="gmx_mpi_d"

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

# v10 QM region (with GLU:213)
QM_SELECTION_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/0_qm_selection"

GRO_FILE="$QM_SELECTION_DIR/reactant.gro"
TOP_FILE="$MOL/build/topol.top"
NDX_FILE="$QM_SELECTION_DIR/qm_index.ndx"
TPR_FILE="$MOL/production/step7_1.tpr"

WATER_O_FILE="$QM_SELECTION_DIR/water_oxygen_indices.txt"
WATER_H_FILE="$QM_SELECTION_DIR/water_hydrogen_indices.txt"

OUTPUT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/1_step_1_scan"

# Templates — use v9 templates (same convergence settings)
# SCRIPT_DIR / HELPERS set in the anchor block above
MDP_TEMPLATE="${HELPERS}/pes_scan_template.mdp"
SLURM_TEMPLATE="${HELPERS}/pes_scan_template.sh"
CP2K_TEMPLATE="${HELPERS}/cp2k_dzvp_template.inp"
CP2K_GENERATOR="${HELPERS}/generate_cp2k_qmkinds.py"
CP2K_LINK_GENERATOR="${HELPERS}/generate_cp2k_links.py"

# ============================================================================
# QM CHARGE — changed for deprotonated GLU:213
# ============================================================================

QM_CHARGE=-1

# ============================================================================
# FROZEN ATOM / SCAN CONFIGURATION (same as v9)
# ============================================================================

FREEZE_CUTOFF=0.5
QM_GROUP_NAME="QMatoms"

RC1_MIN=0.10;  RC1_MAX=0.24;  RC1_STEP=0.02
RC2_MIN=0.14;  RC2_MAX=0.40;  RC2_STEP=0.02

RC1_START=0.18
RC2_START=0.38

FILTER_GRID=true
BAND_WIDTH=0.5

NSTEPS=20000

# ============================================================================
# MAIN
# ============================================================================

echo "============================================================"
echo "Relaxed PES Scan Setup (v10 — GLU:213 in QM)"
echo "============================================================"
echo ""
echo "v10 changes from v9:"
echo "  + GLU:213 (E^H6.50) in QM region"
echo "  + Corridor waters GLU↔GPS"
echo "  + QM charge: $QM_CHARGE (deprotonated GLU)"
echo "  = Same convergence as v9 (emtol=500, EPS_SCF=1e-7)"
echo ""
echo "Reaction coordinates:"
echo "  rc1: N-H distance (${RC1_MIN}-${RC1_MAX} nm, step ${RC1_STEP})"
echo "  rc2: C-O distance (${RC2_MIN}-${RC2_MAX} nm, step ${RC2_STEP})"
echo "  Start: rc1=${RC1_START}, rc2=${RC2_START}"
echo ""

# Check prerequisites
echo "Checking input files..."
MISSING=false
for f in "$GRO_FILE" "$TOP_FILE" "$NDX_FILE" "$TPR_FILE" "$MDP_TEMPLATE" \
         "$SLURM_TEMPLATE" "$CP2K_TEMPLATE" "$CP2K_GENERATOR" "$CP2K_LINK_GENERATOR" \
         "$WATER_O_FILE" "$WATER_H_FILE"; do
    if [ ! -f "$f" ]; then
        echo "  ERROR: Not found: $f"
        MISSING=true
    else
        echo "  OK: $(basename $f)"
    fi
done
[ "$MISSING" = true ] && exit 1

# Verify pull groups
echo ""
echo "Verifying pull groups..."
for group in "His381_ND1" "Thr383_HG1" "Thr383_OG1" "Leu382_C"; do
    if grep -q "\[ $group \]" "$NDX_FILE"; then
        echo "  OK: $group"
    else
        echo "  ERROR: Missing: $group"
        exit 1
    fi
done
echo ""

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

# ============================================================================
# STEP 1: Frozen atom index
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
# STEP 2: CP2K input (QM_KIND + LINK)
# ============================================================================

echo "Step 2: Generating CP2K input..."

# Step 2a: QM_KIND sections
PYTHON="${PYTHON:-python3}"

$PYTHON "$CP2K_GENERATOR" \
    --gro "$GRO_FILE" \
    --ndx "$NDX_FILE" \
    --qm-group "$QM_GROUP_NAME" \
    --water-o "$WATER_O_FILE" \
    --water-h "$WATER_H_FILE" \
    --template "$CP2K_TEMPLATE" \
    --output ./cp2k_intermediate.inp

# Step 2b: LINK sections
LINK_INCLUDE_ARGS=""
TOP_DIR=$(dirname "$TOP_FILE")
[ -d "$TOP_DIR" ] && LINK_INCLUDE_ARGS="$LINK_INCLUDE_ARGS --top-include-dir $TOP_DIR"
TOP_TOPPAR="$TOP_DIR/toppar"
[ -d "$TOP_TOPPAR" ] && LINK_INCLUDE_ARGS="$LINK_INCLUDE_ARGS --top-include-dir $TOP_TOPPAR"

$PYTHON "$CP2K_LINK_GENERATOR" \
    --gro "$GRO_FILE" \
    --top "$TOP_FILE" \
    --ndx "$NDX_FILE" \
    --qm-group "$QM_GROUP_NAME" \
    --template ./cp2k_intermediate.inp \
    --output ./cp2k_opt.inp \
    $LINK_INCLUDE_ARGS

rm -f cp2k_intermediate.inp

if [ -f ./cp2k_opt.inp ]; then
    N_LINKS=$(grep -c "&LINK" cp2k_opt.inp || echo 0)
    N_LINKS=$((N_LINKS / 2))
    echo "  Created: cp2k_opt.inp ($N_LINKS link atoms)"

    # CRITICAL: Update QM charge in CP2K input
    if grep -q "CHARGE 0" cp2k_opt.inp; then
        sed -i "s/CHARGE 0/CHARGE ${QM_CHARGE}/" cp2k_opt.inp
        echo "  Updated: QM charge → $QM_CHARGE"
    elif grep -q "CHARGE" cp2k_opt.inp; then
        sed -i "s/CHARGE .*/CHARGE ${QM_CHARGE}/" cp2k_opt.inp
        echo "  Updated: QM charge → $QM_CHARGE"
    else
        echo "  WARNING: Could not find CHARGE line in cp2k_opt.inp!"
        echo "  Manually set CHARGE $QM_CHARGE in &DFT section"
    fi
else
    echo "  ERROR: CP2K input generation failed!"
    exit 1
fi

# Also update MDP template for QM charge
cp "$MDP_TEMPLATE" ./pes_template.mdp
if grep -q "qmmm-cp2k-qmcharge" ./pes_template.mdp; then
    sed -i "s/qmmm-cp2k-qmcharge.*/qmmm-cp2k-qmcharge      = ${QM_CHARGE}/" ./pes_template.mdp
    echo "  Updated: MDP qmmm-cp2k-qmcharge → $QM_CHARGE"
fi

cp "$SLURM_TEMPLATE" ./slurm_template.sh
echo "  Created: pes_template.mdp, slurm_template.sh"
echo ""

# ============================================================================
# STEP 3: PES scan points (wavefront)
# ============================================================================

echo "Step 3: Setting up PES scan points..."

RC1_VALUES=($(awk "BEGIN {for(i=$RC1_MIN; i<=$RC1_MAX+0.0001; i+=$RC1_STEP) printf \"%.3f \", i}"))
RC2_VALUES=($(awk "BEGIN {for(i=$RC2_MIN; i<=$RC2_MAX+0.0001; i+=$RC2_STEP) printf \"%.3f \", i}"))

N_RC1=${#RC1_VALUES[@]}
N_RC2=${#RC2_VALUES[@]}

echo "  RC1: $N_RC1 points (${RC1_VALUES[0]} to ${RC1_VALUES[-1]} nm)"
echo "  RC2: $N_RC2 points (${RC2_VALUES[0]} to ${RC2_VALUES[-1]} nm)"

# Find start indices
START_I=-1; START_J=-1
for i in "${!RC1_VALUES[@]}"; do
    diff=$(echo "${RC1_VALUES[$i]} - $RC1_START" | bc -l); diff=${diff#-}
    (( $(echo "$diff < 0.001" | bc -l) )) && START_I=$i && break
done
for j in "${!RC2_VALUES[@]}"; do
    diff=$(echo "${RC2_VALUES[$j]} - $RC2_START" | bc -l); diff=${diff#-}
    (( $(echo "$diff < 0.001" | bc -l) )) && START_J=$j && break
done

[ $START_I -lt 0 ] || [ $START_J -lt 0 ] && echo "ERROR: Start point not in grid!" && exit 1
echo "  Start: i=$START_I, j=$START_J (${RC1_VALUES[$START_I]}, ${RC2_VALUES[$START_J]})"
echo ""

POINT_COUNT=0
SKIPPED_COUNT=0
MAX_WAVE=0

echo "# v10 PES scan point info (GLU:213 in QM, charge=$QM_CHARGE)" > point_info.txt
echo "# i j rc1 rc2 wave input_source" >> point_info.txt

for i in "${!RC1_VALUES[@]}"; do
    for j in "${!RC2_VALUES[@]}"; do
        rc1=${RC1_VALUES[$i]}
        rc2=${RC2_VALUES[$j]}

        # Band filter
        if [ "$FILTER_GRID" = true ]; then
            NORM_RC1=$(echo "scale=4; ($rc1 - $RC1_MIN) / ($RC1_MAX - $RC1_MIN)" | bc)
            NORM_RC2=$(echo "scale=4; ($rc2 - $RC2_MIN) / ($RC2_MAX - $RC2_MIN)" | bc)
            DIAG_DIST=$(echo "scale=4; $NORM_RC1 - $NORM_RC2" | bc)
            [ "$(echo "$DIAG_DIST < 0" | bc -l)" -eq 1 ] && DIAG_DIST=$(echo "scale=4; -1 * $DIAG_DIST" | bc)
            if (( $(echo "$DIAG_DIST > $BAND_WIDTH" | bc -l) )); then
                SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
                continue
            fi
        fi

        POINT_COUNT=$((POINT_COUNT + 1))
        POINT_NAME="rc1_${rc1}_rc2_${rc2}"
        POINT_DIR="$OUTPUT_DIR/$POINT_NAME"

        DI=$((i - START_I)); DJ=$((j - START_J))
        [ $DI -lt 0 ] && DI=$((-DI)); [ $DJ -lt 0 ] && DJ=$((-DJ))
        WAVE=$((DI + DJ))
        [ $WAVE -gt $MAX_WAVE ] && MAX_WAVE=$WAVE

        if [ $i -eq $START_I ] && [ $j -eq $START_J ]; then
            INPUT_GRO="$GRO_FILE"
            INPUT_SOURCE="original"
        else
            if [ $i -gt $START_I ]; then NI=$((i-1)); NJ=$j
            elif [ $i -lt $START_I ]; then NI=$((i+1)); NJ=$j
            elif [ $j -gt $START_J ]; then NI=$i; NJ=$((j-1))
            else NI=$i; NJ=$((j+1))
            fi
            NEIGHBOR_RC1=${RC1_VALUES[$NI]}
            NEIGHBOR_RC2=${RC2_VALUES[$NJ]}
            INPUT_GRO="$OUTPUT_DIR/rc1_${NEIGHBOR_RC1}_rc2_${NEIGHBOR_RC2}/pes.gro"
            INPUT_SOURCE="rc1_${NEIGHBOR_RC1}_rc2_${NEIGHBOR_RC2}"
        fi

        echo "$i $j $rc1 $rc2 $WAVE $INPUT_SOURCE" >> point_info.txt
        printf "[%3d] Wave %2d: %s\n" $POINT_COUNT $WAVE "$POINT_NAME"

        mkdir -p "$POINT_DIR/logs"

        RC1_A=$(echo "$rc1 * 10" | bc)
        RC2_A=$(echo "$rc2 * 10" | bc)

        sed -e "s/__RC1__/${rc1}/g" \
            -e "s/__RC2__/${rc2}/g" \
            "$OUTPUT_DIR/pes_template.mdp" > "$POINT_DIR/pes.mdp"

        cp "$OUTPUT_DIR/cp2k_opt.inp" "$POINT_DIR/"

        sed -e "s|__JOB_NAME__|v10_${rc1}_${rc2}|g" \
            -e "s|__WORK_DIR__|${POINT_DIR}|g" \
            -e "s|__RC1__|${rc1}|g" \
            -e "s|__RC2__|${rc2}|g" \
            -e "s|__RC1_A__|${RC1_A}|g" \
            -e "s|__RC2_A__|${RC2_A}|g" \
            -e "s|__WAVE__|${WAVE}|g" \
            -e "s|__INPUT_GRO__|${INPUT_GRO}|g" \
            -e "s|__INPUT_SOURCE__|${INPUT_SOURCE}|g" \
            -e "s|__TOPOL__|${TOP_FILE}|g" \
            -e "s|__INDEX__|${COMBINED_NDX}|g" \
            "$OUTPUT_DIR/slurm_template.sh" > "$POINT_DIR/run.slurm"
        chmod +x "$POINT_DIR/run.slurm"
    done
done

echo ""
echo "  Points: $POINT_COUNT (skipped $SKIPPED_COUNT), Waves: $((MAX_WAVE + 1))"

# ============================================================================
# Helper scripts
# ============================================================================

cat > submit_wavefront.sh << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Submitting v10 PES scan (GLU:213 in QM)..."
declare -A WAVE_DIRS
while read i j rc1 rc2 wave source; do
    [[ "$i" =~ ^# ]] && continue; [ -z "$i" ] && continue
    WAVE_DIRS[$wave]+="rc1_${rc1}_rc2_${rc2} "
done < point_info.txt
MAX_WAVE=0
for w in "${!WAVE_DIRS[@]}"; do [ $w -gt $MAX_WAVE ] && MAX_WAVE=$w; done
PREV_JOBS=""
for wave in $(seq 0 $MAX_WAVE); do
    DIRS="${WAVE_DIRS[$wave]}"; [ -z "$DIRS" ] && continue
    COUNT=$(echo $DIRS | wc -w)
    echo "Wave $wave: $COUNT points"
    WAVE_JOBS=""
    for DIR in $DIRS; do
        DEP=""; [ -n "$PREV_JOBS" ] && DEP="--dependency=afterany:$(echo $PREV_JOBS | tr ' ' ':')"
        JID=$(sbatch $DEP "$DIR/run.slurm" 2>&1 | grep -oP 'Submitted batch job \K\d+' || echo "")
        [ -n "$JID" ] && WAVE_JOBS+="$JID "
    done
    PREV_JOBS="$WAVE_JOBS"
done
echo "Done! Monitor: squeue -u \$USER"
EOF
chmod +x submit_wavefront.sh

cat > check_status.sh << 'EOF'
#!/bin/bash
echo "PES Scan v10 (GLU:213 in QM)"
DONE=0; RUNNING=0; PENDING=0; FAILED=0
for dir in rc1_*/; do
    [ -d "$dir" ] || continue
    if [ -f "$dir/pes.gro" ]; then DONE=$((DONE+1))
    elif [ -f "$dir/pes.log" ]; then
        grep -q "Fatal error" "$dir/pes.log" 2>/dev/null && FAILED=$((FAILED+1)) || RUNNING=$((RUNNING+1))
    else PENDING=$((PENDING+1)); fi
done
echo "Done=$DONE Running=$RUNNING Pending=$PENDING Failed=$FAILED"
EOF
chmod +x check_status.sh

# ============================================================================
# Summary
# ============================================================================

START_DIR="rc1_${RC1_VALUES[$START_I]}_rc2_${RC2_VALUES[$START_J]}"

echo ""
echo "============================================================"
echo "Setup Complete! (v10 — GLU:213 in QM)"
echo "============================================================"
echo ""
echo "Output: $OUTPUT_DIR"
echo "Points: $POINT_COUNT"
echo "Waves:  $((MAX_WAVE + 1))"
echo ""
echo "v10 vs v9:"
echo "  + GLU:213 (E^H6.50) in QM region"
echo "  + Corridor waters"
echo "  + QM charge: $QM_CHARGE"
echo "  = Same convergence, same grid"
echo ""
echo "NEXT:"
echo "  cd $OUTPUT_DIR"
echo "  # Test one point:"
echo "  sbatch ${START_DIR}/run.slurm"
echo "  # Submit all:"
echo "  ./submit_wavefront.sh"
echo "  # Check:"
echo "  ./check_status.sh"
echo "============================================================"
