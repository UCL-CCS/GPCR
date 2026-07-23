#!/bin/bash
# =============================================================================
# setup_step2_scan.sh
#
# Step 2 PES scan: T1 → TH (amide protonation by water)
# E⁻ pathway: deprotonated GLU213 (charge = -1)
#
# Based on the WORKING v10b reoptimization MDP/CP2K setup.
# Only change: add pull-coord3 (Water11640:H1 → THR383:N)
#
# Sequential chain, each point from previous pes.gro.
# First point starts from reopt.gro.
# =============================================================================

set -euo pipefail

echo "========================================================================"
echo "Step 2 PES Scan: T1 → TH (E⁻ pathway)"
echo "v10b — based on working reopt setup"
echo "========================================================================"
echo ""

# =============================================================================
# CONFIGURATION
# =============================================================================

PYTHON="${PYTHON:-python3}"

# --- Repo locations, resolved from this script's own path ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REACTION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"        # 2_reaction_path
REPO_ROOT="$(cd "${REACTION_DIR}/.." && pwd)"            # repo root
HELPERS="${REACTION_DIR}/scripts/helpers"
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"
RUNS_DIR="${REACTION_DIR}"
# RUNS_DIR set in the anchor block above

T1_GRO="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt/T1_restr/reopt.gro"
TOPOL="$MOL/build/topol.top"
BASE_INDEX="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt/combined_index.ndx"
CP2K_INP="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt/cp2k_dzvp.inp"

OUTPUT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/3_step_2_scan"
QM_CHARGE=-1

# New pull groups (1-based GROMACS)
WATER_H1_IDX=168157
WATER_H1_GROUP="Water11640_H1"
AMIDE_N_IDX=6028
AMIDE_N_GROUP="Thr383_N"

# Finer-grid variant (was step2 v10b_2): set RC1_START_A=2.4 and RC1_STEP_A=0.2
# for 0.2 A steps instead of 0.5 A.
# Scan
RC1_START_A=2.5
RC1_END_A=1.0
RC1_STEP_A=0.5

# Hold values (T1 geometry)
RC_NH_HOLD_A=1.05
RC_CO_HOLD_A=1.45

PARTITION="wolpy"
CPUS=32

# =============================================================================
# VALIDATE
# =============================================================================

echo "Validating..."
MISSING=0
for f in "$T1_GRO" "$TOPOL" "$BASE_INDEX" "$CP2K_INP"; do
    [ ! -f "$f" ] && echo "  ERROR: $f" && MISSING=1 || echo "  OK: $(basename $f)"
done
[ "$MISSING" -eq 1 ] && exit 1
echo ""

# =============================================================================
# MEASURE DISTANCES
# =============================================================================

echo "Measuring from reopt.gro..."
$PYTHON << PYEOF
import numpy as np
with open("$T1_GRO") as f: lines = f.readlines()
def pos(i):
    l = lines[i+1]
    return np.array([float(l[20:28])*10, float(l[28:36])*10, float(l[36:44])*10])
def d(i,j): return np.linalg.norm(pos(i)-pos(j))
print(f"  Water11640:H1 -> THR383:N:    {d($WATER_H1_IDX,$AMIDE_N_IDX):.2f} A  (scan starts at $RC1_START_A)")
print(f"  His381:ND1 -> Thr383:HG1:     {d(5999,6035):.2f} A  (hold: $RC_NH_HOLD_A)")
print(f"  Leu382:C -> Thr383:OG1:       {d(6026,6034):.2f} A  (hold: $RC_CO_HOLD_A)")
print(f"  Water11640:O -> Water26204:H2: {d(168156,211850):.2f} A")
print(f"  Water26204:O -> GLU213:OE2:    {d(211848,5524):.2f} A")
PYEOF
echo ""

# =============================================================================
# INDEX FILE
# =============================================================================

echo "Setting up index file..."
mkdir -p "$OUTPUT_DIR"
INDEX_STEP2="$OUTPUT_DIR/index_step2.ndx"
cp "$BASE_INDEX" "$INDEX_STEP2"

for pair in "${WATER_H1_GROUP}:${WATER_H1_IDX}" "${AMIDE_N_GROUP}:${AMIDE_N_IDX}"; do
    GRP=$(echo $pair | cut -d: -f1)
    IDX=$(echo $pair | cut -d: -f2)
    if ! grep -q "\[ ${GRP} \]" "$INDEX_STEP2" 2>/dev/null; then
        echo "" >> "$INDEX_STEP2"
        echo "[ ${GRP} ]" >> "$INDEX_STEP2"
        echo "${IDX}" >> "$INDEX_STEP2"
        echo "  Added: $GRP -> $IDX"
    else
        echo "  Exists: $GRP"
    fi
done

for grp in "QMatoms" "frozen_outer" "His381_ND1" "Thr383_HG1" "Thr383_OG1" "Leu382_C" "$WATER_H1_GROUP" "$AMIDE_N_GROUP"; do
    grep -q "\[ ${grp} \]" "$INDEX_STEP2" && echo "  OK: $grp" || echo "  MISSING: $grp!"
done
echo ""

# =============================================================================
# SCAN DIRECTORIES
# =============================================================================

echo "Setting up scan points..."

RC1_VALUES=$($PYTHON -c "
import numpy as np
vals = np.arange($RC1_START_A, $RC1_END_A - 0.001, -$RC1_STEP_A)
print(' '.join(f'{v:.1f}' for v in vals))
")
echo "  Chain: $(echo $RC1_VALUES | sed 's/ / -> /g')"
echo ""

RC1_ARRAY=($RC1_VALUES)
N_POINTS=${#RC1_ARRAY[@]}

RC_NH_NM=$($PYTHON -c "print(f'{$RC_NH_HOLD_A/10:.4f}')")
RC_CO_NM=$($PYTHON -c "print(f'{$RC_CO_HOLD_A/10:.4f}')")

for i in $(seq 0 $((N_POINTS - 1))); do
    rc1=${RC1_ARRAY[$i]}
    POINT_DIR="$OUTPUT_DIR/rc1_${rc1}"
    mkdir -p "$POINT_DIR"

    if [ $i -eq 0 ]; then
        PREV_GRO="$T1_GRO"
        PREV_LABEL="reopt.gro"
    else
        PREV_GRO="$OUTPUT_DIR/rc1_${RC1_ARRAY[$((i-1))]}/pes.gro"
        PREV_LABEL="rc1_${RC1_ARRAY[$((i-1))]}/pes.gro"
    fi

    RC1_NM=$($PYTHON -c "print(f'{$rc1/10:.4f}')")

    # --- MDP: working reopt + pull-coord3 ---
    cat > "$POINT_DIR/pes.mdp" << MDPEOF
; Step 2 PES: T1->TH (E-), Water H->N = ${rc1} A
; Based on working v10b reopt MDP + added pull-coord3

integrator               = steep
emtol                    = 10
emstep                   = 0.0001
nsteps                   = 50000

nstlog                   = 1
nstcalcenergy            = 1
nstenergy                = 1
nstxout                  = 10
nstfout                  = 10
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

; === PULL CODE: 3 reaction coordinates ===
pull                     = yes
pull-nstxout             = 10
pull-nstfout             = 10
pull-ngroups             = 6
pull-ncoords             = 3

pull-group1-name         = His381_ND1
pull-group2-name         = Thr383_HG1
pull-group3-name         = Thr383_OG1
pull-group4-name         = Leu382_C
pull-group5-name         = ${WATER_H1_GROUP}
pull-group6-name         = ${AMIDE_N_GROUP}

; coord1: N-H distance (HOLD)
pull-coord1-type         = umbrella
pull-coord1-geometry     = distance
pull-coord1-dim          = Y Y Y
pull-coord1-groups       = 1 2
pull-coord1-k            = 250000
pull-coord1-init         = ${RC_NH_NM}
pull-coord1-start        = no
pull-coord1-rate         = 0

; coord2: C-O distance (HOLD)
pull-coord2-type         = umbrella
pull-coord2-geometry     = distance
pull-coord2-dim          = Y Y Y
pull-coord2-groups       = 4 3
pull-coord2-k            = 250000
pull-coord2-init         = ${RC_CO_NM}
pull-coord2-start        = no
pull-coord2-rate         = 0

; coord3: Water H -> Amide N (SCAN)
pull-coord3-type         = umbrella
pull-coord3-geometry     = distance
pull-coord3-dim          = Y Y Y
pull-coord3-groups       = 5 6
pull-coord3-k            = 250000
pull-coord3-init         = ${RC1_NM}
pull-coord3-start        = no
pull-coord3-rate         = 0

; QM/MM
qmmm-cp2k-active         = true
qmmm-cp2k-qmgroup        = QMatoms
qmmm-cp2k-qmmethod       = INPUT
qmmm-cp2k-qmcharge       = ${QM_CHARGE}
qmmm-cp2k-qmmultiplicity = 1
MDPEOF

    # --- CP2K: copy from v10b reopt ---
    cp "$CP2K_INP" "$POINT_DIR/pes_cp2k.inp"

    # --- SLURM ---
    cat > "$POINT_DIR/run.slurm" << SLURMEOF
#!/bin/bash
#SBATCH -J s2_rc1_${rc1}
#SBATCH -p ${PARTITION}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=0
#SBATCH -o ${POINT_DIR}/slurm_%j.out
#SBATCH -e ${POINT_DIR}/slurm_%j.err

echo "========================================"
echo "Step 2 PES: T1->TH (E-)"
echo "RC1 = ${rc1} A (Water H -> N)"
echo "Expected input: ${PREV_LABEL}"
echo "Host: \$(hostname)"
echo "Start: \$(date)"
echo "========================================"

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

cd ${POINT_DIR}

INPUT_GRO="${PREV_GRO}"
if [ ! -f "\$INPUT_GRO" ]; then
    echo "ERROR: Input not found: \$INPUT_GRO"
    exit 1
fi
echo "Using: \$INPUT_GRO"

gmx_mpi_d grompp \\
    -f pes.mdp \\
    -c "\$INPUT_GRO" \\
    -p ${TOPOL} \\
    -n ${INDEX_STEP2} \\
    -o pes.tpr \\
    -qmi pes_cp2k.inp \\
    -maxwarn 10 \\
    2>&1

if [ ! -f pes.tpr ]; then
    echo "ERROR: grompp failed, pes.tpr not created"
    exit 1
fi

gmx_mpi_d mdrun \\
    -s pes.tpr \\
    -o pes.trr \\
    -x pes.xtc \\
    -c pes.gro \\
    -e pes.edr \\
    -g pes.log \\
    -ntomp \${SLURM_CPUS_PER_TASK} \\
    2>&1

echo "Finished: \$(date)"
SLURMEOF
    chmod +x "$POINT_DIR/run.slurm"
    echo "  rc1=${rc1} A <- ${PREV_LABEL}"
done

# =============================================================================
# HELPERS
# =============================================================================

echo ""
echo "Creating helpers..."

cat > "$OUTPUT_DIR/submit_all.sh" << 'SUBMITEOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Submitting Step 2 PES (E-) -- sequential chain"
PREV_JID=""
for dir in $(ls -d rc1_* 2>/dev/null | sort -t_ -k2 -rn); do
    [ -f "$dir/run.slurm" ] || continue
    rc1=$(echo $dir | sed 's/rc1_//')
    if [ -z "$PREV_JID" ]; then
        JID=$(sbatch "$dir/run.slurm" 2>&1 | awk '{print $4}')
    else
        JID=$(sbatch --dependency=afterok:${PREV_JID} "$dir/run.slurm" 2>&1 | awk '{print $4}')
    fi
    echo "  rc1=${rc1}: job ${JID}${PREV_JID:+ (after ${PREV_JID})}"
    PREV_JID=$JID
done
echo ""
echo "Chain submitted. Monitor: squeue -u $USER"
SUBMITEOF
chmod +x "$OUTPUT_DIR/submit_all.sh"

cat > "$OUTPUT_DIR/submit_one.sh" << 'ONEEOF'
#!/bin/bash
cd "$(dirname "$0")"
rc1="${1:?Usage: ./submit_one.sh <rc1>}"
dir="rc1_${rc1}"
[ -f "$dir/run.slurm" ] || { echo "No run.slurm in $dir"; exit 1; }
JID=$(sbatch "$dir/run.slurm" 2>&1 | awk '{print $4}')
echo "Submitted rc1=${rc1}: job $JID"
ONEEOF
chmod +x "$OUTPUT_DIR/submit_one.sh"

cat > "$OUTPUT_DIR/submit_from.sh" << 'FROMEOF'
#!/bin/bash
cd "$(dirname "$0")"
start="${1:?Usage: ./submit_from.sh <rc1>}"
echo "Resubmitting from rc1=${start} onward..."
PREV_JID=""
started=0
for dir in $(ls -d rc1_* 2>/dev/null | sort -t_ -k2 -rn); do
    rc1=$(echo $dir | sed 's/rc1_//')
    [ "$rc1" = "$start" ] && started=1
    [ "$started" -eq 0 ] && continue
    [ -f "$dir/run.slurm" ] || continue
    if [ -z "$PREV_JID" ]; then
        JID=$(sbatch "$dir/run.slurm" 2>&1 | awk '{print $4}')
    else
        JID=$(sbatch --dependency=afterok:${PREV_JID} "$dir/run.slurm" 2>&1 | awk '{print $4}')
    fi
    echo "  rc1=${rc1}: job ${JID}${PREV_JID:+ (after ${PREV_JID})}"
    PREV_JID=$JID
done
FROMEOF
chmod +x "$OUTPUT_DIR/submit_from.sh"

cat > "$OUTPUT_DIR/check_status.sh" << 'STATUSEOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Step 2 PES: T1->TH (E-)"
printf "%-10s %-12s %-22s %-8s\n" "RC1(A)" "Status" "Energy(Ha)" "Steps"
echo "------------------------------------------------------"
for dir in $(ls -d rc1_* 2>/dev/null | sort -t_ -k2 -rn); do
    rc1=$(echo $dir | sed 's/rc1_//')
    if [ -f "$dir/pes.gro" ]; then
        E=$(grep "Total FORCE_EVAL" "$dir"/pes_cp2k-*.out 2>/dev/null | tail -1 | awk '{print $NF}')
        NS=$(grep -c "Total FORCE_EVAL" "$dir"/pes_cp2k-*.out 2>/dev/null || echo "?")
        printf "%-10s %-12s %-22s %-8s\n" "$rc1" "DONE" "${E:-?}" "$NS"
    elif ls "$dir"/slurm_*.out >/dev/null 2>&1; then
        NS=$(grep -c "Total FORCE_EVAL" "$dir"/pes_cp2k-*.out 2>/dev/null || echo "0")
        printf "%-10s %-12s %-22s %-8s\n" "$rc1" "RUNNING" "..." "$NS"
    else
        printf "%-10s %-12s\n" "$rc1" "PENDING"
    fi
done
STATUSEOF
chmod +x "$OUTPUT_DIR/check_status.sh"

cat > "$OUTPUT_DIR/collect_results.sh" << 'COLLECTEOF'
#!/bin/bash
cd "$(dirname "$0")"
CSV="step2_pes_energies.csv"
echo "rc1_A,energy_Ha" > "$CSV"
for dir in $(ls -d rc1_* 2>/dev/null | sort -t_ -k2 -rn); do
    rc1=$(echo $dir | sed 's/rc1_//')
    E=$(grep "Total FORCE_EVAL" "$dir"/pes_cp2k-*.out 2>/dev/null | tail -1 | awk '{print $NF}')
    [ -n "$E" ] && echo "${rc1},${E}" >> "$CSV"
done
python3 << 'PYEOF'
import csv
data = []
with open("step2_pes_energies.csv") as f:
    for row in csv.DictReader(f):
        data.append({"rc1": float(row["rc1_A"]), "E": float(row["energy_Ha"])})
if not data:
    print("No data yet.")
    exit()
data.sort(key=lambda x: -x["rc1"])
E_ref = data[0]["E"]
print("Step 2 PES: T1 -> TH (E- pathway)")
print(f"Reference: rc1={data[0]['rc1']:.1f} A, E={E_ref:.10f} Ha")
print()
print(f"{'RC1(A)':>8s}  {'E(Ha)':>18s}  {'dE(kcal)':>10s}")
print("-" * 40)
for d in data:
    dE = (d["E"] - E_ref) * 627.509
    print(f"{d['rc1']:>8.1f}  {d['E']:>18.10f}  {dE:>+10.2f}")
E_max = max(d["E"] for d in data)
print()
print(f"Max barrier: {(E_max - E_ref) * 627.509:+.2f} kcal/mol")
print("Paper E- reference: T1->TH barrier ~+18 kcal/mol")
PYEOF
COLLECTEOF
chmod +x "$OUTPUT_DIR/collect_results.sh"

echo ""
echo "========================================================================"
echo "SETUP COMPLETE"
echo "========================================================================"
echo ""
echo "  Output:    $OUTPUT_DIR"
echo "  Pathway:   E- (charge=${QM_CHARGE})"
echo "  Chain:     $(echo $RC1_VALUES | sed 's/ / -> /g') A"
echo "  emtol:     10, no time limit"
echo ""
echo "  Submit: cd $OUTPUT_DIR && ./submit_all.sh"
echo "  Status: ./check_status.sh"
echo "  Results: ./collect_results.sh"
echo "========================================================================"
