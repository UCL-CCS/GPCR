#!/bin/bash
#
# qm_region_selection.sh - Generate GROMACS index file for QM/MM simulations
#
# v10 changes from v7:
#   + GLU:213 (E^H6.50) — full residue + BB LEU:212, SER:214
#   + TYR:384 full residue (was BB_AFTER) + BB PHE:385
#   + Corridor water selection GLU:213 ↔ THR:383:N (not just GPS-local)
#   + Water capping to MAX_WATERS closest to corridor midpoint
#   - QM charge: -1 (deprotonated GLU:213)
#   = Otherwise identical to v7 (same helpers, same flow)
#
# Usage:
#   ./qm_region_selection.sh

set -e

# ============================================================================
# ENVIRONMENT CONFIGURATION
# ============================================================================

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs
PYTHON="${PYTHON:-python3}"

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

GRO_FILE="$MOL/analysis/data/nh_distance/min_NH_distance.gro"
MD_TPR="$MOL/production/step7_1.tpr"

OUTPUT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/0_qm_selection"
OUTPUT_NDX="qm_index.ndx"

# SCRIPT_DIR / HELPERS set in the anchor block above
PYTHON_SCRIPT="${HELPERS}/build_qm_index.py"
PYTHON_UPDATE_CP2K="${HELPERS}/update_cp2k_waters.py"

CP2K_TEMPLATE="${HELPERS}/cp2k_dzvp_template.inp"
CP2K_OUTPUT="cp2k_qmmm_dzvp.inp"

# ============================================================================
# WATER SELECTION PARAMETERS — corridor between GLU:213 and GPS
# ============================================================================

WATER_CUTOFF_GLU=0.9   # nm (9 Å) from GLU:213 OE
WATER_CUTOFF_GPS=0.9   # nm (9 Å) from THR:383:N
MAX_WATERS=10

WATER_REF_GPS="(resnr 383 and name N)"
WATER_REF_GLU="(resnr 213 and (name OE1 or name OE2))"
WATER_SELECTION="same residue as (resname TIP3 and within ${WATER_CUTOFF_GLU} of ${WATER_REF_GLU} and within ${WATER_CUTOFF_GPS} of ${WATER_REF_GPS})"

# ============================================================================
# QM REGION DEFINITION (PROTEIN) — v10 expanded
# ============================================================================

QM_SELECTIONS=(
    # ── F348 (Phe) for π-π stacking with His381 ──
    "PHE:348:ALL"
    "BB_BEFORE:VAL:347"
    "BB_AFTER:TRP:349"

    # ── GLU:213 (E^H6.50) — water coordinator + proton donor ──
    "GLU:213:ALL"
    "BB_BEFORE:LEU:212"
    "BB_AFTER:SER:214"

    # ── Core GPS triad (H-L-T, residues 381-383) ──
    "HSE:381:ALL"
    "LEU:382:ALL"
    "THR:383:ALL"
    "BB_BEFORE:ASN:380"

    # ── GPS+2: TYR:384 full residue ──
    "TYR:384:ALL"
    "BB_AFTER:PHE:385"
)

# ============================================================================
# PULL GROUPS FOR PES SCAN
# ============================================================================

PULL_ATOMS=(
    "His381_ND1:HSE:381:ND1"
    "Thr383_HG1:THR:383:HG1"
    "Thr383_OG1:THR:383:OG1"
    "Leu382_C:LEU:382:C"
)

# ============================================================================
# MAIN SCRIPT
# ============================================================================

echo "============================================================"
echo "QM Index Generator for GROMACS-CP2K (v10)"
echo "============================================================"
echo ""
echo "v10 = v7 + GLU:213 (E^H6.50) + corridor waters"
echo ""
echo "QM region:"
echo "  PHE:348   (π-π)       + BB VAL:347, TRP:349"
echo "  GLU:213   (E^H6.50)   + BB LEU:212, SER:214"
echo "  HSE:381   (catalytic His)"
echo "  LEU:382   (peptide bond)"
echo "  THR:383   (nucleophile)"
echo "  TYR:384   (GPS+2)     + BB PHE:385"
echo "  ASN:380   (BB_BEFORE GPS)"
echo ""
echo "QM charge: -1 (deprotonated GLU:213)"
echo ""
echo "Water selection: corridor GLU:213 ↔ THR:383:N"
echo "  GLU cutoff: ${WATER_CUTOFF_GLU} nm"
echo "  GPS cutoff: ${WATER_CUTOFF_GPS} nm"
echo "  Max waters: ${MAX_WATERS}"
echo ""

# Check prerequisites
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "Error: Cannot find $PYTHON_SCRIPT"
    exit 1
fi

if [ ! -f "$GRO_FILE" ]; then
    echo "Error: GRO file not found: $GRO_FILE"
    exit 1
fi

if ! command -v "$GMX_CMD" &> /dev/null; then
    echo "Error: GROMACS command '$GMX_CMD' not found."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

echo "Configuration:"
echo "  Input:       $(basename $GRO_FILE)"
echo "  Output dir:  $OUTPUT_DIR"
echo "  Output file: $OUTPUT_NDX"
echo ""

cp "$GRO_FILE" ./reactant.gro
echo "Copied reactant structure to: reactant.gro"
echo ""

# ============================================================================
# STEP 1: Generate protein QM region index
# ============================================================================

echo "============================================================"
echo "Step 1: Selecting protein QM atoms"
echo "============================================================"

CMD="$PYTHON $PYTHON_SCRIPT"
CMD="$CMD --gro-file $GRO_FILE"
CMD="$CMD --output-dir $OUTPUT_DIR"
CMD="$CMD --output-ndx protein_qm_temp.ndx"
CMD="$CMD --gmx $GMX_CMD"
CMD="$CMD --qm-group-name QMatoms_protein"
CMD="$CMD --no-standard-groups"
CMD="$CMD --verbose"

for sel in "${QM_SELECTIONS[@]}"; do
    CMD="$CMD \"$sel\""
done

echo "Running protein QM selection..."
eval $CMD

PROTEIN_QM_COUNT=$(grep -v "^\[" protein_qm_temp.ndx | wc -w)
echo ""
echo "Protein QM atoms: $PROTEIN_QM_COUNT"

# ============================================================================
# STEP 2: Select water molecules — corridor GLU:213 ↔ GPS
# ============================================================================

echo ""
echo "============================================================"
echo "Step 2: Selecting corridor waters (GLU:213 ↔ THR:383:N)"
echo "============================================================"

echo "Selection: $WATER_SELECTION"
echo ""

$GMX_CMD select \
    -f "$GRO_FILE" \
    -s "$MD_TPR" \
    -select "$WATER_SELECTION" \
    -on waters_gps_core.ndx \
    2>&1 | grep -v "^$" | head -20

if [ -f waters_gps_core.ndx ]; then
    WATER_ATOM_COUNT_RAW=$(grep -v "^\[" waters_gps_core.ndx | wc -w)
    WATER_MOL_COUNT_RAW=$((WATER_ATOM_COUNT_RAW / 3))
    echo ""
    echo "Water atoms from selection: $WATER_ATOM_COUNT_RAW (~$WATER_MOL_COUNT_RAW molecules)"
else
    echo "WARNING: No waters selected! Check selection criteria."
    WATER_ATOM_COUNT_RAW=0
    WATER_MOL_COUNT_RAW=0
fi
echo ""

# ============================================================================
# STEP 3: Rank and cap waters, extract O/H indices
# ============================================================================

echo "============================================================"
echo "Step 3: Ranking and capping waters (max $MAX_WATERS)"
echo "============================================================"

export OUTPUT_DIR GRO_FILE MAX_WATERS

$PYTHON - << 'PYEOF'
import numpy as np, os, sys

out_dir = os.environ['OUTPUT_DIR']
gro_file = os.environ['GRO_FILE']
max_w = int(os.environ['MAX_WATERS'])

# Read all water atom indices from gmx select output
all_indices = set()
ndx_path = os.path.join(out_dir, 'waters_gps_core.ndx')
if not os.path.isfile(ndx_path):
    print("  No waters_gps_core.ndx found — writing empty files")
    for fname in ['water_oxygen_indices.txt', 'water_hydrogen_indices.txt']:
        open(os.path.join(out_dir, fname), 'w').write('')
    sys.exit(0)

with open(ndx_path) as f:
    for line in f:
        if line.startswith('['): continue
        all_indices.update(int(x) for x in line.split())

# Read GRO
with open(gro_file) as f:
    f.readline(); n = int(f.readline().strip())
    gro_lines = [f.readline() for _ in range(n)]

# Find O atoms
o_indices = [i for i in sorted(all_indices) if gro_lines[i-1][10:15].strip().startswith('O')]
print(f"  Water O atoms from selection: {len(o_indices)}")

# Corridor midpoint: between GLU:213 OE and THR:383:N
ref_atoms = {(213,'OE1'),(213,'OE2'),(383,'N')}
rc_pts = []
for line in gro_lines:
    rn, an = int(line[0:5]), line[10:15].strip()
    if (rn, an) in ref_atoms:
        rc_pts.append([float(line[20:28]), float(line[28:36]), float(line[36:44])])
midpoint = np.mean(rc_pts, axis=0)

# Rank by distance to midpoint
water_data = []
for idx in o_indices:
    line = gro_lines[idx - 1]
    rn = int(line[0:5])
    pos = np.array([float(line[20:28]), float(line[28:36]), float(line[36:44])])
    dist = np.linalg.norm(pos - midpoint)
    water_data.append((idx, dist, rn))
    print(f"    O idx={idx:>6d}  resid={rn:>5d}  dist={dist*10:.1f} Å from midpoint")
water_data.sort(key=lambda x: x[1])

if len(water_data) > max_w:
    print(f"\n  Capping from {len(water_data)} to {max_w} waters (keeping closest)")
    dropped = water_data[max_w:]
    for idx, dist, rn in dropped:
        print(f"    DROPPED: O idx={idx} resid={rn} dist={dist*10:.1f} Å")
water_data = water_data[:max_w]

water_o = [w[0] for w in water_data]
water_h = []
for o in water_o:
    water_h.extend([o+1, o+2])

# Sanity check
for h in water_h:
    an = gro_lines[h-1][10:15].strip()
    if not an.startswith('H'):
        print(f"  WARNING: atom {h} is '{an}', expected H")

print(f"\n  Final: {len(water_o)} O + {len(water_h)} H = {len(water_o)+len(water_h)} atoms")

with open(os.path.join(out_dir, 'water_oxygen_indices.txt'), 'w') as f:
    f.write(' '.join(map(str, sorted(water_o))))
with open(os.path.join(out_dir, 'water_hydrogen_indices.txt'), 'w') as f:
    f.write(' '.join(map(str, sorted(water_h))))
PYEOF

# Read back the capped counts
WATER_O_COUNT=$(cat water_oxygen_indices.txt 2>/dev/null | wc -w)
WATER_H_COUNT=$(cat water_hydrogen_indices.txt 2>/dev/null | wc -w)
WATER_ATOM_COUNT=$((WATER_O_COUNT + WATER_H_COUNT))
WATER_MOL_COUNT=$WATER_O_COUNT

echo ""
echo "Capped water: $WATER_ATOM_COUNT atoms ($WATER_MOL_COUNT molecules)"
echo ""

# ============================================================================
# STEP 4: Combine protein + CAPPED water QM atoms
# ============================================================================

echo "============================================================"
echo "Step 4: Combining protein + capped water QM atoms"
echo "============================================================"

PROTEIN_INDICES=$(grep -v "^\[" protein_qm_temp.ndx | tr '\n' ' ')
WATER_O=$(cat water_oxygen_indices.txt 2>/dev/null || echo "")
WATER_H=$(cat water_hydrogen_indices.txt 2>/dev/null || echo "")
WATER_INDICES="$WATER_O $WATER_H"

echo "[ QMatoms ]" > qmatoms_combined.ndx
echo "$PROTEIN_INDICES $WATER_INDICES" | tr -s ' ' '\n' | grep -v '^$' | sort -n | uniq | tr '\n' ' ' | fold -s -w 80 >> qmatoms_combined.ndx

TOTAL_QM=$(echo "$PROTEIN_INDICES $WATER_INDICES" | wc -w)
echo "Total QM atoms: $TOTAL_QM (protein=$PROTEIN_QM_COUNT + water=$WATER_ATOM_COUNT)"

# ============================================================================
# STEP 5: Generate complete index file with all groups
# ============================================================================

echo ""
echo "============================================================"
echo "Step 5: Generating complete index file"
echo "============================================================"

echo "q" | $GMX_CMD make_ndx -f "$GRO_FILE" -o standard_groups.ndx 2>&1 | grep -E "^\s*[0-9]+" | head -20

cat standard_groups.ndx > "$OUTPUT_NDX"
cat qmatoms_combined.ndx >> "$OUTPUT_NDX"

echo "" >> "$OUTPUT_NDX"
echo "; Pull atom groups for PES scan" >> "$OUTPUT_NDX"

for pa in "${PULL_ATOMS[@]}"; do
    GROUP_NAME=$(echo "$pa" | cut -d: -f1)
    RESNAME=$(echo "$pa" | cut -d: -f2)
    RESNR=$(echo "$pa" | cut -d: -f3)
    ATOMNAME=$(echo "$pa" | cut -d: -f4)

    ATOM_IDX=$(awk -v rn="$RESNR" -v an="$ATOMNAME" '
        NR > 2 {
            resnum = substr($0, 1, 5) + 0
            atomname = substr($0, 11, 5)
            gsub(/^ +| +$/, "", atomname)
            atomnum = substr($0, 16, 5) + 0
            if (resnum == rn && atomname == an) {
                print atomnum
                exit
            }
        }
    ' "$GRO_FILE")

    if [ -n "$ATOM_IDX" ]; then
        echo "[ $GROUP_NAME ]" >> "$OUTPUT_NDX"
        echo "$ATOM_IDX" >> "$OUTPUT_NDX"
        echo "  $GROUP_NAME -> atom $ATOM_IDX"
    else
        echo "  WARNING: Could not find $GROUP_NAME ($RESNAME:$RESNR:$ATOMNAME)"
    fi
done

# ============================================================================
# STEP 6: Measure key distances for validation
# ============================================================================

echo ""
echo "============================================================"
echo "Step 6: Validating reactant geometry"
echo "============================================================"

echo "Measuring key distances..."

$GMX_CMD distance -f "$GRO_FILE" -s "$GRO_FILE" \
    -select "com of (resid 381 and name ND1) plus com of (resid 383 and name HG1)" \
    -oall /tmp/d_hbond.xvg -xvg none 2>/dev/null
D_HBOND=$(tail -1 /tmp/d_hbond.xvg 2>/dev/null | awk '{printf "%.2f", $2*10}')

$GMX_CMD distance -f "$GRO_FILE" -s "$GRO_FILE" \
    -select "com of (resid 348 and name CZ) plus com of (resid 381 and name CE1)" \
    -oall /tmp/d_pipi.xvg -xvg none 2>/dev/null
D_PIPI=$(tail -1 /tmp/d_pipi.xvg 2>/dev/null | awk '{printf "%.2f", $2*10}')

$GMX_CMD distance -f "$GRO_FILE" -s "$GRO_FILE" \
    -select "com of (resid 383 and name OG1) plus com of (resid 382 and name C)" \
    -oall /tmp/d_oc.xvg -xvg none 2>/dev/null
D_OC=$(tail -1 /tmp/d_oc.xvg 2>/dev/null | awk '{printf "%.2f", $2*10}')

$GMX_CMD distance -f "$GRO_FILE" -s "$GRO_FILE" \
    -select "com of (resid 213 and name OE2) plus com of (resid 383 and name N)" \
    -oall /tmp/d_glu.xvg -xvg none 2>/dev/null
D_GLU=$(tail -1 /tmp/d_glu.xvg 2>/dev/null | awk '{printf "%.2f", $2*10}')

rm -f /tmp/d_hbond.xvg /tmp/d_pipi.xvg /tmp/d_oc.xvg /tmp/d_glu.xvg

echo ""
echo "Reactant geometry:"
echo "  His381:ND1 - Thr383:HG1 (H-bond):     $D_HBOND Å"
echo "  F348:CZ - His381:CE1 (π-π):           $D_PIPI Å"
echo "  Thr383:OG1 - Leu382:C (attack):        $D_OC Å"
echo "  GLU213:OE2 - THR383:N (corridor):      $D_GLU Å"

# ============================================================================
# STEP 7: Update CP2K template with water indices
# ============================================================================

echo ""
echo "============================================================"
echo "Step 7: Generating CP2K input file with waters"
echo "============================================================"

if [ -f "$CP2K_TEMPLATE" ]; then
    if [ -f "$PYTHON_UPDATE_CP2K" ]; then
        echo "Updating CP2K template with water indices..."
        $PYTHON "$PYTHON_UPDATE_CP2K" \
            --water-o water_oxygen_indices.txt \
            --water-h water_hydrogen_indices.txt \
            --template "$CP2K_TEMPLATE" \
            --output "$CP2K_OUTPUT"

        if [ -f "$CP2K_OUTPUT" ]; then
            echo "  Created: $OUTPUT_DIR/$CP2K_OUTPUT"
        else
            echo "  WARNING: CP2K update failed"
        fi
    else
        echo "WARNING: $PYTHON_UPDATE_CP2K not found"
    fi
else
    echo "NOTE: CP2K template not found: $CP2K_TEMPLATE"
fi

WATER_O=$(cat water_oxygen_indices.txt 2>/dev/null || echo "")
WATER_H=$(cat water_hydrogen_indices.txt 2>/dev/null || echo "")

cat > cp2k_qm_water_snippet.txt << SNIPPET
; =========================================================================
; WATER ATOMS FOR CP2K QM REGION (v10 — corridor GLU:213 ↔ GPS)
; =========================================================================

; Add to &QM_KIND O section:
$WATER_O

; Add to &QM_KIND H section:
$WATER_H

; Total water atoms: $WATER_ATOM_COUNT ($WATER_MOL_COUNT molecules)
; QM charge: -1 (deprotonated GLU:213)
SNIPPET

echo "Reference snippet saved to: cp2k_qm_water_snippet.txt"

# ============================================================================
# Cleanup
# ============================================================================

rm -f protein_qm_temp.ndx standard_groups.ndx 2>/dev/null || true

# ============================================================================
# Summary
# ============================================================================

echo ""
echo "============================================================"
echo "SUMMARY (v10 — v7 + GLU:213)"
echo "============================================================"
echo ""
echo "Output directory: $OUTPUT_DIR"
echo ""
echo "Files created:"
echo "  - reactant.gro"
echo "  - $OUTPUT_NDX"
echo "  - waters_gps_core.ndx          (raw: $WATER_MOL_COUNT_RAW molecules)"
echo "  - water_oxygen_indices.txt     (capped: $WATER_MOL_COUNT molecules)"
echo "  - water_hydrogen_indices.txt"
[ -f "$OUTPUT_DIR/$CP2K_OUTPUT" ] && echo "  - $CP2K_OUTPUT"
echo "  - cp2k_qm_water_snippet.txt"
echo ""
echo "QM Region:"
echo "  PHE:348    (π-π stacking)         + BB VAL:347, TRP:349"
echo "  GLU:213    (E^H6.50, water coord) + BB LEU:212, SER:214"
echo "  HSE:381    (catalytic His)"
echo "  LEU:382    (peptide bond)"
echo "  THR:383    (nucleophile)"
echo "  TYR:384    (GPS+2)                + BB PHE:385"
echo "  ASN:380    (BB_BEFORE GPS)"
echo ""
echo "  Protein:   $PROTEIN_QM_COUNT atoms"
echo "  Water:     $WATER_ATOM_COUNT atoms ($WATER_MOL_COUNT molecules)"
echo "  TOTAL:     $TOTAL_QM atoms"
echo "  QM charge: -1"
echo ""
echo "Distances:"
echo "  ND1-HG1:   $D_HBOND Å"
echo "  OG1-C:     $D_OC Å"
echo "  π-π:       $D_PIPI Å"
echo "  GLU-GPS:   $D_GLU Å"
echo ""
echo "NEXT: bash setup_step1_scan.sh"
echo "============================================================"
