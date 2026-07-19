#!/bin/bash
#
# setup_reoptimization_b3lyp.sh
#
# Re-optimize R, T1, TH geometries at B3LYP/DZVP level (ADMM)
# v10 QM region (GLU:213 + corridor waters), charge=-1
#
# Input geometries (PBE/DZVP optimized):
#   R:  2_step_1_reopt/R_restr/reopt.gro   (rc1=0.240, rc2=0.380)
#   T1: 2_step_1_reopt/T1_restr/reopt.gro  (rc1=0.100, rc2=0.140)
#   TH: 3_step_2_scan/rc1_1.0/pes.gro (rc1=0.105, rc2=0.145)
#
# B3LYP via ADMM with cFIT3 auxiliary basis (same as v8f but v10 QM region)
# Restrained only — umbrella on rc1 (N-H) and rc2 (C-O)
# emtol=10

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

TOP_FILE="$MOL/build/topol.top"
NDX_FILE="$QM_SELECTION_DIR/qm_index.ndx"
TPR_FILE="$MOL/production/step7_1.tpr"

WATER_O_FILE="$QM_SELECTION_DIR/water_oxygen_indices.txt"
WATER_H_FILE="$QM_SELECTION_DIR/water_hydrogen_indices.txt"

OUTPUT_DIR="${REACTION_DIR}/2_qmmm_reoptimization/b3lyp_restrained"

# SCRIPT_DIR / HELPERS set in the anchor block above
CP2K_GENERATOR="${HELPERS}/generate_cp2k_qmkinds.py"
CP2K_LINK_GENERATOR="${HELPERS}/generate_cp2k_links.py"

# ============================================================================
# QM/MM PARAMETERS
# ============================================================================

QM_CHARGE=-1
FREEZE_CUTOFF=0.5
QM_GROUP_NAME="QMatoms"

EMTOL=10
EMSTEP=0.0001
NSTEPS=30000
NSTXOUT=10
PULL_K=250000

# ============================================================================
# GEOMETRIES
# ============================================================================
# Format: LABEL:RC1:RC2:SOURCE_GRO

R_GRO="$PBE_REOPT_DIR/R_restr/reopt.gro"
T1_GRO="$PBE_REOPT_DIR/T1_restr/reopt.gro"
TH_GRO="${REACTION_DIR}/1_qmmm_reaction_path_construction/3_step_2_scan/rc1_1.0/pes.gro"

GEOMETRIES=(
    "R_restr:0.240:0.380:$R_GRO"
    "T1_restr:0.100:0.140:$T1_GRO"
    "TH_restr:0.105:0.145:$TH_GRO"
)

# ============================================================================
# MAIN
# ============================================================================

echo "============================================================"
echo "B3LYP/DZVP Reoptimization (v10 QM region, emtol=$EMTOL)"
echo "============================================================"
echo ""
echo "  QM region: v10 (GLU:213 + corridor waters, charge=$QM_CHARGE)"
echo "  Functional: B3LYP via ADMM (cFIT3 auxiliary basis)"
echo "  emtol: $EMTOL, nsteps: $NSTEPS"
echo ""
echo "  Geometries:"
for geom in "${GEOMETRIES[@]}"; do
    label=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)
    src=$(echo "$geom" | cut -d: -f4-)
    echo "    $label: rc1=$rc1 rc2=$rc2 ← $(basename $src)"
done
echo ""

# ============================================================================
# Check prerequisites
# ============================================================================

echo "Checking input files..."
MISSING=false
for f in "$TOP_FILE" "$NDX_FILE" "$TPR_FILE" "$WATER_O_FILE" "$WATER_H_FILE" \
         "$CP2K_GENERATOR" "$CP2K_LINK_GENERATOR"; do
    [ ! -f "$f" ] && echo "  ERROR: $f" && MISSING=true || echo "  OK: $(basename $f)"
done

for geom in "${GEOMETRIES[@]}"; do
    src=$(echo "$geom" | cut -d: -f4-)
    label=$(echo "$geom" | cut -d: -f1)
    [ ! -f "$src" ] && echo "  ERROR: $label source: $src" && MISSING=true \
        || echo "  OK: $label → $(basename $src)"
done

[ "$MISSING" = true ] && exit 1

echo ""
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

REF_GRO="$R_GRO"

$GMX_CMD select \
    -f "$REF_GRO" \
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
# Step 2: CP2K input (B3LYP/DZVP + ADMM)
# ============================================================================

echo "Step 2: Generating CP2K input (B3LYP/DZVP + ADMM)..."

cat > "$OUTPUT_DIR/cp2k_b3lyp_template.inp" << 'CP2K_EOF'
&GLOBAL
  PRINT_LEVEL LOW
  PROJECT GROMACS
  RUN_TYPE ENERGY_FORCE
&END GLOBAL
&FORCE_EVAL
  METHOD QMMM
  &DFT
    CHARGE -1
    MULTIPLICITY 1
    BASIS_SET_FILE_NAME  BASIS_MOLOPT
    BASIS_SET_FILE_NAME  BASIS_ADMM
    POTENTIAL_FILE_NAME  POTENTIAL
    &AUXILIARY_DENSITY_MATRIX_METHOD
      METHOD BASIS_PROJECTION
      ADMM_PURIFICATION_METHOD MO_DIAG
    &END AUXILIARY_DENSITY_MATRIX_METHOD
    &MGRID
      NGRIDS 5
      CUTOFF 450
      REL_CUTOFF 60
      COMMENSURATE
    &END MGRID
    &SCF
      SCF_GUESS RESTART
      EPS_SCF 1.0E-7
      MAX_SCF 200
      &OT  T
        MINIMIZER  CG
        STEPSIZE   0.05
        PRECONDITIONER FULL_ALL
        ENERGY_GAP 0.01
      &END OT
      &OUTER_SCF  T
        MAX_SCF 50
        EPS_SCF 1.0E-7
      &END OUTER_SCF
    &END SCF
    &XC
      DENSITY_CUTOFF     1.0E-10
      GRADIENT_CUTOFF    1.0E-10
      TAU_CUTOFF         1.0E-10
      &XC_FUNCTIONAL B3LYP
      &END XC_FUNCTIONAL
      &HF
        FRACTION 0.20
        &SCREENING
          EPS_SCHWARZ 1.0E-6
          SCREEN_ON_INITIAL_P FALSE
        &END SCREENING
        &INTERACTION_POTENTIAL
          POTENTIAL_TYPE TRUNCATED
          CUTOFF_RADIUS 6.0
          T_C_G_DATA t_c_g.dat
        &END INTERACTION_POTENTIAL
        &MEMORY
          MAX_MEMORY 8000
        &END MEMORY
      &END HF
    &END XC
    &QS
     METHOD GPW
     EPS_DEFAULT 1.0E-12
     EXTRAPOLATION ASPC
     EXTRAPOLATION_ORDER  3
    &END QS
    &PRINT
      &MOMENTS OFF
      &END MOMENTS
    &END PRINT
  &END DFT
  &QMMM
    &CELL
      A 22.000 0.000 0.000
      B 0.000 22.000 0.000
      C 0.000 0.000 22.000
      PERIODIC XYZ
    &END CELL
    CENTER EVERY_STEP
    CENTER_GRID TRUE
    &WALLS
      TYPE REFLECTIVE
    &END WALLS
    ECOUPL GAUSS
    USE_GEEP_LIB 12
    &PERIODIC
      GMAX     1.0E+00
      &MULTIPOLE ON
         RCUT     1.0E+01
         EWALD_PRECISION     1.0E-06
      &END
    &END PERIODIC
    &PRINT
      &QMMM_LINK_INFO  SILENT
        &EACH
          QS_SCF 0
          MD 1
        &END EACH
      &END QMMM_LINK_INFO
      &PROGRAM_RUN_INFO  LOW
      &END PROGRAM_RUN_INFO
    &END PRINT
    
    __QM_KIND_SECTIONS__

    __LINK_SECTIONS__

  &END QMMM
  &MM
    &FORCEFIELD
      DO_NONBONDED FALSE
    &END FORCEFIELD
    &POISSON
      &EWALD
        EWALD_TYPE NONE
      &END EWALD
    &END POISSON
  &END MM
  &SUBSYS
    &CELL
      A 186.879 0.000 0.000
      B 0.000 186.879 0.000
      C 0.000 0.000 332.801
      PERIODIC XYZ
    &END CELL
    &TOPOLOGY
      COORD_FILE_NAME reopt_cp2k.pdb
      COORD_FILE_FORMAT PDB
      CHARGE_EXTENDED TRUE
      CONNECTIVITY OFF
      &GENERATE
         &ISOLATED_ATOMS
            LIST 1..1173254
         &END
      &END GENERATE
    &END TOPOLOGY
    &KIND H  
      ELEMENT H  
      BASIS_SET DZVP-MOLOPT-GTH
      BASIS_SET AUX_FIT cFIT3
      POTENTIAL GTH-PBE
    &END KIND
    &KIND C  
      ELEMENT C  
      BASIS_SET DZVP-MOLOPT-GTH
      BASIS_SET AUX_FIT cFIT3
      POTENTIAL GTH-PBE
    &END KIND
    &KIND N  
      ELEMENT N  
      BASIS_SET DZVP-MOLOPT-GTH
      BASIS_SET AUX_FIT cFIT3
      POTENTIAL GTH-PBE
    &END KIND
    &KIND O  
      ELEMENT O  
      BASIS_SET DZVP-MOLOPT-GTH
      BASIS_SET AUX_FIT cFIT3
      POTENTIAL GTH-PBE
    &END KIND
    &KIND S
      ELEMENT S
      BASIS_SET DZVP-MOLOPT-GTH
      BASIS_SET AUX_FIT cFIT3
      POTENTIAL GTH-PBE
    &END KIND
  &END SUBSYS
&END FORCE_EVAL
CP2K_EOF

echo "  Created: cp2k_b3lyp_template.inp"

echo "  Generating QM_KIND sections..."
$PYTHON "$CP2K_GENERATOR" \
    --gro "$REF_GRO" \
    --ndx "$NDX_FILE" \
    --qm-group "$QM_GROUP_NAME" \
    --water-o "$WATER_O_FILE" \
    --water-h "$WATER_H_FILE" \
    --template "$OUTPUT_DIR/cp2k_b3lyp_template.inp" \
    --output "$OUTPUT_DIR/cp2k_intermediate.inp"

echo "  Generating LINK sections..."
LINK_ARGS=""
TOP_DIR=$(dirname "$TOP_FILE")
[ -d "$TOP_DIR" ] && LINK_ARGS="$LINK_ARGS --top-include-dir $TOP_DIR"
[ -d "$TOP_DIR/toppar" ] && LINK_ARGS="$LINK_ARGS --top-include-dir $TOP_DIR/toppar"

$PYTHON "$CP2K_LINK_GENERATOR" \
    --gro "$REF_GRO" \
    --top "$TOP_FILE" \
    --ndx "$NDX_FILE" \
    --qm-group "$QM_GROUP_NAME" \
    --template "$OUTPUT_DIR/cp2k_intermediate.inp" \
    --output "$OUTPUT_DIR/cp2k_b3lyp.inp" \
    $LINK_ARGS

rm -f "$OUTPUT_DIR/cp2k_intermediate.inp"

N_LINKS=$(grep -c "&LINK" "$OUTPUT_DIR/cp2k_b3lyp.inp" || echo 0)
N_LINKS=$((N_LINKS / 2))
echo "  Created: cp2k_b3lyp.inp ($N_LINKS link atoms)"

# Verify charge
if grep -q "CHARGE ${QM_CHARGE}" "$OUTPUT_DIR/cp2k_b3lyp.inp"; then
    echo "  Verified: QM charge = $QM_CHARGE"
else
    echo "  Patching QM charge..."
    sed -i "s/CHARGE .*/CHARGE ${QM_CHARGE}/" "$OUTPUT_DIR/cp2k_b3lyp.inp"
fi
echo ""

# ============================================================================
# Step 3: MDP template (restrained)
# ============================================================================

echo "Step 3: Generating MDP template..."

cat > "$OUTPUT_DIR/reopt_restr_template.mdp" << MDP_EOF
; B3LYP/DZVP restrained reoptimization — v10 QM region
; Umbrella restraints on rc1 (N-H) and rc2 (C-O)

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

; === PULL CODE ===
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

echo "Step 4: Setting up geometries..."

for geom in "${GEOMETRIES[@]}"; do
    label=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)
    SRC_GRO=$(echo "$geom" | cut -d: -f4-)

    echo ""
    echo "  Setting up: $label (rc1=$rc1 rc2=$rc2)"

    WORK_DIR="$OUTPUT_DIR/$label"
    mkdir -p "$WORK_DIR/logs"

    cp "$SRC_GRO" "$WORK_DIR/conf.gro"
    cp "$OUTPUT_DIR/cp2k_b3lyp.inp" "$WORK_DIR/cp2k_opt.inp"

    # MDP
    sed -e "s|__RC1__|${rc1}|g" \
        -e "s|__RC2__|${rc2}|g" \
        "$OUTPUT_DIR/reopt_restr_template.mdp" > "$WORK_DIR/reopt.mdp"

    # SLURM
    cat > "$WORK_DIR/run.slurm" << SLURMEOF
#!/bin/bash
#SBATCH -J b3v10_${label}
#SBATCH -p wolpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH -o ${WORK_DIR}/slurm_%j.out
#SBATCH -e ${WORK_DIR}/slurm_%j.err

echo "B3LYP/DZVP reopt: ${label}"
echo "rc1=${rc1} rc2=${rc2}"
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
        printf "    Distances: N-H=%.3f  C-O=%.3f Å\n", \
            sqrt((Nx-Hx)^2+(Ny-Hy)^2+(Nz-Hz)^2)*10, \
            sqrt((Cx-Ox)^2+(Cy-Oy)^2+(Cz-Oz)^2)*10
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
echo "Submitting B3LYP/DZVP reoptimization (v10)..."
for name in R_restr T1_restr TH_restr; do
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
echo "B3LYP/DZVP Reoptimization Status (v10)"
printf "%-12s %8s %12s\n" "Point" "Steps" "Status"
echo "------------------------------------"
for name in R_restr T1_restr TH_restr; do
    [ -d "$name" ] || continue
    STEPS="---"; STATUS="PENDING"
    if [ -f "$name/reopt.gro" ]; then
        STEPS=$(grep -c "Steepest Descents" "$name/reopt.log" 2>/dev/null || echo "?")
        if grep -q "converged to Fmax" "$name/reopt.log" 2>/dev/null; then
            STATUS="CONVERGED"
        else
            STATUS="COMPLETED"
        fi
    elif [ -f "$name/reopt.log" ]; then
        grep -q "Fatal error" "$name/reopt.log" && STATUS="FAILED" || STATUS="RUNNING"
    fi
    printf "%-12s %8s %12s\n" "$name" "$STEPS" "$STATUS"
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
echo "B3LYP/DZVP Reoptimization Results (v10)"
echo "============================================================"
echo ""

declare -A ENERGIES

for name in R_restr T1_restr TH_restr; do
    [ -d "$name" ] && [ -f "$name/reopt.edr" ] || continue
    cd "$name"
    TMP=$(mktemp /tmp/energy_XXXXXX.xvg)
    # Columns: $2=Pull, $3=QM, $4=Pot
    echo "14 13 12 0" | $GMX energy -f reopt.edr -o "$TMP" 2>/dev/null
    LAST=$(grep -v "^[#@]" "$TMP" | tail -1)
    PULL=$(echo "$LAST" | awk '{print $2}')
    QM=$(echo "$LAST" | awk '{print $3}')
    POT=$(echo "$LAST" | awk '{print $4}')
    rm -f "$TMP"

    ENERGIES["${name}_pot"]="$POT"
    ENERGIES["${name}_qm"]="$QM"
    ENERGIES["${name}_pull"]="$PULL"
    cd ..
done

printf "%-12s %14s %14s %10s %14s\n" "Point" "Pot(kJ)" "QM(kJ)" "Pull(kJ)" "Unbiased(kJ)"
echo "------------------------------------------------------------------------"
for name in R_restr T1_restr TH_restr; do
    P="${ENERGIES[${name}_pot]}"
    Q="${ENERGIES[${name}_qm]}"
    PL="${ENERGIES[${name}_pull]}"
    if [ -n "$P" ]; then
        UB=$(echo "$P - $PL" | bc -l)
        printf "%-12s %14.2f %14.2f %10.2f %14.2f\n" "$name" "$P" "$Q" "$PL" "$UB"
    else
        printf "%-12s %14s\n" "$name" "N/A"
    fi
done

echo ""
echo "Relative energies (vs R_restr, unbiased, kcal/mol):"

R_UB=$(echo "${ENERGIES[R_restr_pot]} - ${ENERGIES[R_restr_pull]}" | bc -l 2>/dev/null)
for name in R_restr T1_restr TH_restr; do
    P="${ENERGIES[${name}_pot]}"
    PL="${ENERGIES[${name}_pull]}"
    if [ -n "$P" ] && [ -n "$R_UB" ]; then
        UB=$(echo "$P - $PL" | bc -l)
        dE=$(echo "($UB - $R_UB) / 4.184" | bc -l)
        printf "  %-12s %+10.2f kcal/mol\n" "$name" "$dE"
    fi
done

echo ""
echo "Paper reference (B3-LYP/def2-TZVP, E⁻):"
echo "  T1: +27.2 kcal/mol"
echo "  TH: +45.2 kcal/mol"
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
echo "Setup Complete! (B3LYP/DZVP v10, emtol=$EMTOL)"
echo "============================================================"
echo ""
echo "  Output: $OUTPUT_DIR"
echo ""
printf "  %-12s %-10s %-10s %-30s %s\n" "Directory" "rc1(nm)" "rc2(nm)" "Source" "TPR"
echo "  -----------------------------------------------------------------------"
for geom in "${GEOMETRIES[@]}"; do
    label=$(echo "$geom" | cut -d: -f1)
    rc1=$(echo "$geom" | cut -d: -f2)
    rc2=$(echo "$geom" | cut -d: -f3)
    src=$(echo "$geom" | cut -d: -f4-)
    tpr="✗"
    [ -f "$OUTPUT_DIR/$label/reopt.tpr" ] && tpr="✓"
    printf "  %-12s %-10s %-10s %-30s %s\n" "$label" "$rc1" "$rc2" "$(basename $src)" "$tpr"
done
echo ""
echo "  cd $OUTPUT_DIR"
echo "  ./submit_all.sh"
echo "  ./check_status.sh"
echo "  ./analyze_results.sh"
echo "============================================================"
