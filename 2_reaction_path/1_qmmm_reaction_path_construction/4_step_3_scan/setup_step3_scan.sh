#!/bin/bash
# =============================================================================
# setup_step3_scan.sh
#
# Step 3: TH → E (ring opening)
# Simple 1D scan: just pull N-C apart, everything else free.
#
# RC (scan): THR383:N — LEU382:C  1.6 → 3.0 Å, step 0.2 Å
# No other restraints.
#
# Starting from TH geometry (step 2, rc1_1.0/pes.gro)
# =============================================================================

set -euo pipefail

PYTHON="${PYTHON:-python3}"

# --- Repo locations, resolved from this script's own path ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REACTION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"        # 2_reaction_path
REPO_ROOT="$(cd "${REACTION_DIR}/.." && pwd)"            # repo root
HELPERS="${REACTION_DIR}/scripts/helpers"
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"
RUNS_DIR="${REACTION_DIR}"
# RUNS_DIR set in the anchor block above
# SCRIPT_DIR / HELPERS set in the anchor block above

TOPOL="$MOL/build/topol.top"
TH_GRO="${REACTION_DIR}/1_qmmm_reaction_path_construction/3_step_2_scan/rc1_1.0/pes.gro"
BASE_INDEX="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt/combined_index.ndx"
CP2K_INP="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt/cp2k_dzvp.inp"

OUTPUT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/4_step_3_scan"
QM_CHARGE=-1
PARTITION="wolpy"
CPUS=32

# Scan
RC_START_A=1.6
RC_END_A=3.0
RC_STEP_A=0.2

echo "========================================================================"
echo "Step 3: TH → E (N-C scan only)"
echo "========================================================================"
echo "  Input:  $TH_GRO"
echo "  Output: $OUTPUT_DIR"
echo "  Scan:   N-C ${RC_START_A} → ${RC_END_A} Å, step ${RC_STEP_A} Å"
echo ""

# Validate
for f in "$TH_GRO" "$TOPOL" "$BASE_INDEX" "$CP2K_INP"; do
    [ ! -f "$f" ] && echo "ERROR: $f" && exit 1 || echo "  OK: $(basename $f)"
done
echo ""

# Measure starting distances
echo "Starting distances (TH):"
$PYTHON << PYEOF
import numpy as np
with open("$TH_GRO") as f: lines = f.readlines()
def pos(i):
    l = lines[i+1]
    return np.array([float(l[20:28])*10, float(l[28:36])*10, float(l[36:44])*10])
def d(i,j): return np.linalg.norm(pos(i)-pos(j))
print(f"  THR383:N — LEU382:C:     {d(6028,6026):.2f} Å  (scan)")
print(f"  LEU382:C — THR383:OG1:   {d(6026,6034):.2f} Å  (ester, free)")
print(f"  Water11640:O — THR383:N: {d(168156,6028):.2f} Å  (hydroxide, free)")
print(f"  His381:ND1 — THR383:HG1: {d(5999,6035):.2f} Å  (free)")
PYEOF
echo ""

mkdir -p "$OUTPUT_DIR"

# Index: ensure Thr383_N and Leu382_C groups exist
INDEX="$OUTPUT_DIR/combined_index.ndx"
cp "$BASE_INDEX" "$INDEX"

THR_N_IDX=6028
if ! grep -q "\[ Thr383_N \]" "$INDEX" 2>/dev/null; then
    echo "" >> "$INDEX"
    echo "[ Thr383_N ]" >> "$INDEX"
    echo "$THR_N_IDX" >> "$INDEX"
    echo "  Added: Thr383_N"
fi

# Leu382_C should already exist from step 1 PES scan
grep -q "\[ Leu382_C \]" "$INDEX" && echo "  OK: Leu382_C" || {
    echo "  ERROR: Leu382_C missing from index!"; exit 1
}
echo ""

# CP2K
cp "$CP2K_INP" "$OUTPUT_DIR/cp2k_opt.inp"

# Scan points
RC_VALUES=$($PYTHON -c "
import numpy as np
vals = np.arange($RC_START_A, $RC_END_A + 0.001, $RC_STEP_A)
print(' '.join(f'{v:.1f}' for v in vals))
")
echo "Chain: $(echo $RC_VALUES | sed 's/ / → /g')"
echo ""

RC_ARRAY=($RC_VALUES)
N_POINTS=${#RC_ARRAY[@]}

# Setup each point
echo "Setting up $N_POINTS points..."

for i in $(seq 0 $((N_POINTS - 1))); do
    rc=${RC_ARRAY[$i]}
    POINT_DIR="$OUTPUT_DIR/nc_${rc}"
    mkdir -p "$POINT_DIR"

    if [ $i -eq 0 ]; then
        PREV_GRO="$TH_GRO"
        PREV_LABEL="TH (rc1_1.0)"
    else
        PREV_GRO="$OUTPUT_DIR/nc_${RC_ARRAY[$((i-1))]}/pes.gro"
        PREV_LABEL="nc_${RC_ARRAY[$((i-1))]}"
    fi

    RC_NM=$($PYTHON -c "print(f'{$rc/10:.4f}')")

    # MDP
    cat > "$POINT_DIR/pes.mdp" << MDPEOF
; Step 3: TH→E, N-C = ${rc} Å (umbrella)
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

; === PULL: N-C distance only ===
pull                     = yes
pull-nstxout             = 10
pull-nstfout             = 10
pull-ngroups             = 2
pull-ncoords             = 1

pull-group1-name         = Thr383_N
pull-group2-name         = Leu382_C

pull-coord1-type         = umbrella
pull-coord1-geometry     = distance
pull-coord1-dim          = Y Y Y
pull-coord1-groups       = 1 2
pull-coord1-k            = 250000
pull-coord1-init         = ${RC_NM}
pull-coord1-start        = no
pull-coord1-rate         = 0

; QM/MM
qmmm-cp2k-active         = true
qmmm-cp2k-qmgroup        = QMatoms
qmmm-cp2k-qmmethod       = INPUT
qmmm-cp2k-qmcharge       = ${QM_CHARGE}
qmmm-cp2k-qmmultiplicity = 1
MDPEOF

    # CP2K
    cp "$OUTPUT_DIR/cp2k_opt.inp" "$POINT_DIR/"

    # SLURM
    cat > "$POINT_DIR/run.slurm" << SLURMEOF
#!/bin/bash
#SBATCH -J s3nc_${rc}
#SBATCH -p ${PARTITION}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=0
#SBATCH -o ${POINT_DIR}/slurm_%j.out
#SBATCH -e ${POINT_DIR}/slurm_%j.err

echo "Step 3: N-C = ${rc} Å"
echo "Input: ${PREV_LABEL}"
echo "Host: \$(hostname), Start: \$(date)"

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

cd ${POINT_DIR}

INPUT_GRO="${PREV_GRO}"
if [ ! -f "\$INPUT_GRO" ]; then
    echo "ERROR: \$INPUT_GRO not found"
    exit 1
fi

gmx_mpi_d grompp \\
    -f pes.mdp \\
    -c "\$INPUT_GRO" \\
    -p ${TOPOL} \\
    -n ${INDEX} \\
    -o pes.tpr \\
    -qmi cp2k_opt.inp \\
    -maxwarn 3 2>&1

if [ ! -f pes.tpr ]; then
    echo "ERROR: grompp failed"
    exit 1
fi

gmx_mpi_d mdrun \\
    -s pes.tpr \\
    -o pes.trr \\
    -c pes.gro \\
    -e pes.edr \\
    -g pes.log \\
    -ntomp \${SLURM_CPUS_PER_TASK} 2>&1

echo "Done: \$(date)"

# Distances
awk '
NR > 2 {
    rn = substr(\$0,1,5)+0; an = substr(\$0,11,5); gsub(/ /,"",an)
    x = substr(\$0,21,8)+0; y = substr(\$0,29,8)+0; z = substr(\$0,37,8)+0
    if (rn==383 && an=="N")   { Nx=x; Ny=y; Nz=z }
    if (rn==382 && an=="C")   { Cx=x; Cy=y; Cz=z }
    if (rn==383 && an=="OG1") { Ox=x; Oy=y; Oz=z }
}
END {
    nc = sqrt((Nx-Cx)^2+(Ny-Cy)^2+(Nz-Cz)^2)*10
    co = sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10
    printf "  N-C = %.3f Å", nc
    if (nc > 2.5) printf "  → ESTER!"
    printf "\\n  C-OG1 = %.3f Å\\n", co
}' pes.gro

grep -E "converge|Fmax" pes.log | tail -3
SLURMEOF
    chmod +x "$POINT_DIR/run.slurm"
    echo "  nc=${rc} Å ← ${PREV_LABEL}"
done

# Submit script
cat > "$OUTPUT_DIR/submit_all.sh" << 'SUBEOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Submitting Step 3 N-C scan (sequential)"
PREV_JID=""
for dir in $(ls -d nc_* 2>/dev/null | sort -t_ -k2 -n); do
    [ -f "$dir/run.slurm" ] || continue
    if [ -z "$PREV_JID" ]; then
        JID=$(sbatch "$dir/run.slurm" 2>&1 | awk '{print $4}')
    else
        JID=$(sbatch --dependency=afterany:${PREV_JID} "$dir/run.slurm" 2>&1 | awk '{print $4}')
    fi
    echo "  $dir: job $JID${PREV_JID:+ (after $PREV_JID)}"
    PREV_JID=$JID
done
SUBEOF
chmod +x "$OUTPUT_DIR/submit_all.sh"

cat > "$OUTPUT_DIR/check_status.sh" << 'STATEOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Step 3: N-C scan"
for dir in $(ls -d nc_* 2>/dev/null | sort -t_ -k2 -n); do
    rc=$(echo $dir | sed 's/nc_//')
    if [ -f "$dir/pes.gro" ]; then
        nc=$(awk 'NR>2{rn=substr($0,1,5)+0;an=substr($0,11,5);gsub(/ /,"",an);x=substr($0,21,8)+0;y=substr($0,29,8)+0;z=substr($0,37,8)+0;if(rn==383&&an=="N"){Nx=x;Ny=y;Nz=z};if(rn==382&&an=="C"){Cx=x;Cy=y;Cz=z}}END{printf "%.2f",sqrt((Nx-Cx)^2+(Ny-Cy)^2+(Nz-Cz)^2)*10}' "$dir/pes.gro")
        ester=""
        [ "$(echo "$nc > 2.5" | bc -l)" -eq 1 ] && ester=" ← ESTER!"
        printf "  nc=%s  DONE  (actual N-C = %s Å%s)\n" "$rc" "$nc" "$ester"
    elif ls "$dir"/slurm_*.out >/dev/null 2>&1; then
        printf "  nc=%s  RUNNING\n" "$rc"
    else
        printf "  nc=%s  PENDING\n" "$rc"
    fi
done
STATEOF
chmod +x "$OUTPUT_DIR/check_status.sh"

echo ""
echo "========================================================================"
echo "SETUP COMPLETE"
echo "========================================================================"
echo ""
echo "  Output: $OUTPUT_DIR"
echo "  Points: $N_POINTS (${RC_START_A} → ${RC_END_A} Å, step ${RC_STEP_A})"
echo "  Pull:   umbrella, k=250000, N-C only"
echo "  Chain:  sequential (afterany)"
echo ""
echo "  cd $OUTPUT_DIR"
echo "  ./submit_all.sh"
echo "  ./check_status.sh"
echo "========================================================================"
