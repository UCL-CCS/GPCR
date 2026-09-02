#!/bin/bash
#
# setup_reoptimization_OH_moved_rest_b3lyp.sh
#
# P reconstruction, OH_moved branch: reoptimization of three manually placed
# candidate geometries in which the hydroxide oxygen (water 11640, atom 168156)
# has been displaced onto the ester carbon (Leu382 C, atom 6026).
#
# Mode: restrained (O(hydroxide)-C held)
# One umbrella restraint: Hydroxide_O (168156) - Leu382:C (6026),
# held at the value of the starting structure. Nothing else is restrained.
#
# Input:  input/<struct>.gro
# Output: rest_b3lyp/t2_from_<struct>_b3lyp/  (beside this script)
#
# B3LYP/DZVP+ADMM (cp2k_b3lyp.inp from 2_qmmm_reoptimization/b3lyp_restrained)
# v10 QM region, charge=-1, emtol=10
#
# frozen_outer is reused from 2_qmmm_reoptimization/b3lyp_restrained/combined_index.ndx: the displaced
# hydroxide does not change the "not same residue as within 0.5 of group
# QMatoms" selection.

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
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"

REF_DIR="${REACTION_DIR}/2_qmmm_reoptimization/b3lyp_restrained"

TOP_FILE="$MOL/build/topol.top"
BASE_INDEX="$REF_DIR/combined_index.ndx"
CP2K_INP="$REF_DIR/cp2k_b3lyp.inp"

INPUT_DIR="$SCRIPT_DIR/input"
OUTPUT_DIR="$SCRIPT_DIR/rest_b3lyp"

# ============================================================================
# QM/MM PARAMETERS
# ============================================================================

QM_CHARGE=-1

EMTOL=10
EMSTEP=0.0001
NSTEPS=30000
NSTXOUT=10
PULL_K=250000
CPUS=32

# Pull group for the restrained mode (Leu382_C is already in the base index)
HYDROXIDE_O_IDX=168156
HYDROXIDE_O_GROUP="Hydroxide_O"

# structure : pull-coord1-init (nm) : starting O-C (A)
STRUCTS=("E_OH_moved2:0.1094:1.094" "E_OH_moved3:0.1288:1.288" "E_OH_moved4:0.1116:1.116")

# ============================================================================
# MAIN
# ============================================================================

echo "============================================================"
echo "P reconstruction (OH_moved): rest / B3LYP/DZVP+ADMM"
echo "============================================================"
echo ""
echo "  QM region: v10 (charge=$QM_CHARGE)"
echo "  Functional: B3LYP/DZVP+ADMM"
echo "  Mode: restrained (O(hydroxide)-C held)"
echo "  emtol: $EMTOL, nsteps: $NSTEPS, pull-k: $PULL_K"
echo ""
echo "  Input:  $INPUT_DIR"
echo "  Output: $OUTPUT_DIR"
echo ""

# ============================================================================
# Check prerequisites
# ============================================================================

echo "Checking input files..."
MISSING=false
for f in "$TOP_FILE" "$BASE_INDEX" "$CP2K_INP"; do
    [ ! -f "$f" ] && echo "  ERROR: $f" && MISSING=true || echo "  OK: $(basename $f)"
done
for entry in "${STRUCTS[@]}"; do
    S=$(echo $entry | cut -d: -f1)
    [ ! -f "$INPUT_DIR/${S}.gro" ] && echo "  ERROR: $INPUT_DIR/${S}.gro" && MISSING=true \
        || echo "  OK: ${S}.gro"
done
[ "$MISSING" = true ] && exit 1
echo ""

mkdir -p "$OUTPUT_DIR"

# ============================================================================
# Step 1: Index file (shared by the three runs of this mode)
# ============================================================================

echo "Step 1: Preparing index file..."

COMBINED_NDX="$OUTPUT_DIR/combined_index.ndx"
cp "$BASE_INDEX" "$COMBINED_NDX"

if ! grep -q "\\[ ${HYDROXIDE_O_GROUP} \\]" "$COMBINED_NDX" 2>/dev/null; then
    echo "" >> "$COMBINED_NDX"
    echo "[ ${HYDROXIDE_O_GROUP} ]" >> "$COMBINED_NDX"
    echo "${HYDROXIDE_O_IDX}" >> "$COMBINED_NDX"
    echo "  Added: ${HYDROXIDE_O_GROUP} -> ${HYDROXIDE_O_IDX}"
fi

for group in "QMatoms" "frozen_outer" "Leu382_C" "$HYDROXIDE_O_GROUP"; do
    grep -q "\[ $group \]" "$COMBINED_NDX" && echo "  OK: $group" \
        || { echo "  ERROR: Missing: $group"; exit 1; }
done
echo "  Created: $COMBINED_NDX"
echo ""

# ============================================================================
# Step 2: Per-structure setup
# ============================================================================

echo "Step 2: Setting up the three runs..."
echo ""

for entry in "${STRUCTS[@]}"; do
    S=$(echo $entry | cut -d: -f1)
    RC_NM=$(echo $entry | cut -d: -f2)
    RC_A=$(echo $entry | cut -d: -f3)

    LABEL="t2_from_${S}_b3lyp"
    WORK_DIR="$OUTPUT_DIR/$LABEL"
    mkdir -p "$WORK_DIR/logs"

    cp "$INPUT_DIR/${S}.gro" "$WORK_DIR/conf.gro"
    cp "$CP2K_INP" "$WORK_DIR/cp2k_opt.inp"

    # --- MDP ---
    cat > "$WORK_DIR/reopt.mdp" << MDP_EOF
; T2 manual reoptimization - ${LABEL} - B3LYP/DZVP+ADMM
; Mode: restrained (O(hydroxide)-C held)
; emtol=$EMTOL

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

; === PULL CODE: O(hydroxide) - C(ester) held at the starting value ===
pull                     = yes
pull-nstxout             = ${NSTXOUT}
pull-nstfout             = ${NSTXOUT}
pull-ngroups             = 2
pull-ncoords             = 1

pull-group1-name         = ${HYDROXIDE_O_GROUP}
pull-group2-name         = Leu382_C

pull-coord1-type         = umbrella
pull-coord1-geometry     = distance
pull-coord1-dim          = Y Y Y
pull-coord1-groups       = 1 2
pull-coord1-k            = ${PULL_K}
pull-coord1-init         = ${RC_NM}
pull-coord1-start        = no
pull-coord1-rate         = 0

; QM/MM
qmmm-cp2k-active         = true
qmmm-cp2k-qmgroup        = QMatoms
qmmm-cp2k-qmmethod       = INPUT
qmmm-cp2k-qmcharge       = ${QM_CHARGE}
qmmm-cp2k-qmmultiplicity = 1
MDP_EOF

    # --- diagnostic awk (written once per run dir; read at run time) ---
    cat > "$WORK_DIR/analyze.awk" << 'AWKEOF'
# T2 geometry report. Atoms are addressed by line position (NR-2 = 1-based atom
# index) because the .gro residue-number and atom-number fields both wrap at
# 99999 and four TIP3 residues print as 11640.
function dst(ax,ay,az, bx,by,bz) { return sqrt((ax-bx)^2+(ay-by)^2+(az-bz)^2)*10 }
function ang(ax,ay,az, bx,by,bz, cx,cy,cz,   ux,uy,uz,vx,vy,vz,du,dv,cs) {
    ux=ax-bx; uy=ay-by; uz=az-bz
    vx=cx-bx; vy=cy-by; vz=cz-bz
    du=sqrt(ux*ux+uy*uy+uz*uz); dv=sqrt(vx*vx+vy*vy+vz*vz)
    cs=(ux*vx+uy*vy+uz*vz)/(du*dv)
    if (cs> 1) cs= 1
    if (cs<-1) cs=-1
    return atan2(sqrt(1-cs*cs), cs) * 57.2957795130823
}
NR > 2 {
    i = NR - 2
    x = substr($0,21,8)+0; y = substr($0,29,8)+0; z = substr($0,37,8)+0
    if (i==168156) { Ox=x;  Oy=y;  Oz=z  }
    if (i==168157) { H1x=x; H1y=y; H1z=z }
    if (i==168158) { H2x=x; H2y=y; H2z=z }
    if (i==6011)   { Ax=x;  Ay=y;  Az=z  }
    if (i==6026)   { Cx=x;  Cy=y;  Cz=z  }
    if (i==6027)   { Px=x;  Py=y;  Pz=z  }
    if (i==6028)   { Nx=x;  Ny=y;  Nz=z  }
    if (i==6029)   { Bx=x;  By=y;  Bz=z  }
    if (i==6034)   { Gx=x;  Gy=y;  Gz=z  }
}
END {
    oc  = dst(Ox,Oy,Oz, Cx,Cy,Cz)
    oh2 = dst(Ox,Oy,Oz, H2x,H2y,H2z)
    ohn = dst(Ox,Oy,Oz, Bx,By,Bz)
    oh1 = dst(Ox,Oy,Oz, H1x,H1y,H1z)
    og  = dst(Ox,Oy,Oz, Gx,Gy,Gz)
    on  = dst(Ox,Oy,Oz, Nx,Ny,Nz)
    ceo = dst(Cx,Cy,Cz, Px,Py,Pz)
    co  = dst(Cx,Cy,Cz, Gx,Gy,Gz)
    nc  = dst(Nx,Ny,Nz, Cx,Cy,Cz)
    s  = ang(Px,Py,Pz, Cx,Cy,Cz, Gx,Gy,Gz)
    s += ang(Px,Py,Pz, Cx,Cy,Cz, Ax,Ay,Az)
    s += ang(Gx,Gy,Gz, Cx,Cy,Cz, Ax,Ay,Az)
    nH = 0
    if (oh2 < 1.3) nH++
    if (ohn < 1.3) nH++
    if (oh1 < 1.3) nH++
    printf "    O(hyd)-C   = %6.3f   C=O   = %6.3f   C-OG1 = %6.3f A\n", oc, ceo, co
    printf "    O(hyd)-OG1 = %6.3f   O-N   = %6.3f   N-C   = %6.3f A\n", og, on, nc
    printf "    O-H2 = %6.3f   O-HN = %6.3f   O-H1 = %6.3f A\n", oh2, ohn, oh1
    printf "    sum of angles at C = %6.1f deg   (360 planar sp2, ~328 tetrahedral)\n", s
    printf "    protons on atom 168156: %d  ->  %s\n", nH, \
           (nH==1 ? "HYDROXIDE (intact)" : (nH==2 ? "WATER - NUCLEOPHILE LOST" : "unexpected"))
    if (nH != 1) printf "    *** the hydroxide has been protonated; this run is not T2_H ***\n"
    if (oc < 1.60 && ceo > 1.26 && s < 340 && nH == 1)
        printf "    -> TETRAHEDRAL INTERMEDIATE T2_H\n"
    else if (oc > 2.20)
        printf "    -> hydroxide has moved away from the carbon\n"
}
AWKEOF

    # --- SLURM ---
    cat > "$WORK_DIR/run.slurm" << SLURMEOF
#!/bin/bash
#SBATCH -J rb_$(echo $S | sed 's/E_OH_moved//')
#SBATCH -p wolpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=0
#SBATCH -o ${WORK_DIR}/slurm_%j.out
#SBATCH -e ${WORK_DIR}/slurm_%j.err

echo "OH_moved reopt: ${LABEL} (B3LYP/DZVP+ADMM, restrained (O(hydroxide)-C held))"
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

    # --- grompp now, so the tpr exists before submission ---
    cd "$WORK_DIR"
    $GMX_CMD grompp -f reopt.mdp -c conf.gro -p "$TOP_FILE" -n "$COMBINED_NDX" \
        -qmi cp2k_opt.inp -o reopt.tpr -maxwarn 5 > grompp.log 2>&1 || true
    if [ ! -f "reopt.tpr" ]; then
        echo "  $LABEL: WARNING grompp failed"
        tail -5 grompp.log
    else
        echo "  $LABEL: tpr ok, held at $RC_NM nm"
    fi
    awk -f analyze.awk conf.gro
    cd "$OUTPUT_DIR"
    echo ""
done

# ============================================================================
# Step 3: Helpers
# ============================================================================

echo "Step 3: Creating helpers..."

cat > "$OUTPUT_DIR/submit_all.sh" << 'SUBEOF'
#!/bin/bash
cd "$(dirname "$0")"
for d in t2_from_*/; do
    d=${d%/}
    if [ -f "$d/reopt.tpr" ]; then
        echo "  $d: $(sbatch $d/run.slurm 2>&1)"
    else
        echo "  $d: SKIPPED (no tpr)"
    fi
done
echo "Monitor: squeue -u $USER"
SUBEOF
chmod +x "$OUTPUT_DIR/submit_all.sh"

cat > "$OUTPUT_DIR/check_status.sh" << 'STATEOF'
#!/bin/bash
cd "$(dirname "$0")"
printf "  %-32s %-12s %-10s %-9s %-6s\n" "Run" "Status" "Fmax" "O-C(A)" "H on O"
echo "  ----------------------------------------------------------------------"
for d in t2_from_*/; do
    d=${d%/}
    ST="PENDING"; FM="---"; OC="---"; NH="-"
    if [ -f "$d/reopt.gro" ]; then
        FM=$(grep "Maximum force" "$d/reopt.log" 2>/dev/null | tail -1 | awk '{printf "%.0f", $4}')
        grep -q "converged to Fmax" "$d/reopt.log" 2>/dev/null && ST="CONVERGED" || ST="STALLED"
        read OC NH <<< $(awk 'NR>2{i=NR-2;x=substr($0,21,8)+0;y=substr($0,29,8)+0;z=substr($0,37,8)+0
            if(i==168156){Ox=x;Oy=y;Oz=z}; if(i==6026){Cx=x;Cy=y;Cz=z}
            if(i==168158){ax=x;ay=y;az=z}; if(i==6029){bx=x;by=y;bz=z}
            if(i==168157){cx=x;cy=y;cz=z}}
            END{oc=sqrt((Ox-Cx)^2+(Oy-Cy)^2+(Oz-Cz)^2)*10; n=0
                if(sqrt((Ox-ax)^2+(Oy-ay)^2+(Oz-az)^2)*10<1.3)n++
                if(sqrt((Ox-bx)^2+(Oy-by)^2+(Oz-bz)^2)*10<1.3)n++
                if(sqrt((Ox-cx)^2+(Oy-cy)^2+(Oz-cz)^2)*10<1.3)n++
                printf "%.3f %d", oc, n}' "$d/reopt.gro")
    elif [ -f "$d/reopt.log" ]; then
        ST="RUNNING"
    fi
    printf "  %-32s %-12s %-10s %-9s %-6s\n" "$d" "$ST" "$FM" "$OC" "$NH"
done
echo "  (H on O must be 1 - a 2 means the hydroxide was protonated)"
STATEOF
chmod +x "$OUTPUT_DIR/check_status.sh"

cat > "$OUTPUT_DIR/analyze_results.sh" << 'ANAEOF'
#!/bin/bash
# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs
cd "$(dirname "$0")"
for d in t2_from_*/; do
    d=${d%/}
    echo "=== $d"
    if [ -f "$d/reopt.edr" ]; then
        TMP=$(mktemp /tmp/e_XXXXXX.xvg)
        echo "Potential" | gmx_mpi_d energy -f "$d/reopt.edr" -o "$TMP" 2>/dev/null | \
            grep -i "^Potential" | head -1 | sed 's/^/    /'
        rm -f "$TMP"
        grep -E "Potential Energy|Maximum force" "$d/reopt.log" 2>/dev/null | tail -2 | sed 's/^/    /'
        awk -f "$d/analyze.awk" "$d/reopt.gro" 2>/dev/null
    else
        echo "    no reopt.edr yet"
    fi
done
ANAEOF
chmod +x "$OUTPUT_DIR/analyze_results.sh"

echo "  submit_all.sh, check_status.sh, analyze_results.sh"

echo ""
echo "============================================================"
echo "Setup Complete!  rest / B3LYP/DZVP+ADMM"
echo "============================================================"
echo ""
echo "  Output: $OUTPUT_DIR"
for entry in "${STRUCTS[@]}"; do
    S=$(echo $entry | cut -d: -f1); RC=$(echo $entry | cut -d: -f3)
    printf "    %-34s  start O-C = %s A  (held)\n" "t2_from_${S}_b3lyp" "$RC"
done
echo ""
echo "  cd $OUTPUT_DIR"
echo "  ./submit_all.sh"
echo "  ./check_status.sh"
echo "  ./analyze_results.sh"
echo "============================================================"
