#!/bin/bash
#
# Step 05 — QM/MM → PySCF interface.
# Extracts the QM region and the MM point-charge field for each geometry and
# writes <GEOM>.npz + <GEOM>.json, consumed by 2_embedding/.
#
# Run on a login node (fast, no SLURM needed).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"          # 3_multiscale_qsci
REPO_ROOT="$(cd "${STAGE_DIR}/.." && pwd)"
HELPERS="${STAGE_DIR}/scripts/helpers"
source "${HELPERS}/common.sh"

# Load the PySCF python environment for your site (edit as needed):
#   e.g.  source "$HOME/venvs/pyscf/bin/activate"   or   module load python
PYTHON="${PYTHON:-python3}"

EXTRACT_PY="${HELPERS}/extract_qmmm_for_pyscf.py"
OUTPUT_DIR="${SCRIPT_DIR}/interface"

echo "============================================================"
echo "Step 05: QM/MM -> PySCF interface  ($STRUCT_LABEL)"
echo "============================================================"
echo "  MM cutoff:  ${MM_CUTOFF_A} A  (mode: ${MM_MODE})"
echo "  QM charge:  ${QM_CHARGE}   spin: ${QM_SPIN}"
echo "  Output:     ${OUTPUT_DIR}"
echo ""

MISSING=false
for f in "$EXTRACT_PY" "$TOP_FILE"; do
    [ ! -f "$f" ] && echo "  MISSING: $f" && MISSING=true
done
for GEOM in $GEOM_ORDER; do
    GRO="${GEOM_GRO[$GEOM]}"
    [ ! -f "$GRO" ] && echo "  MISSING: $GEOM -> $GRO" && MISSING=true || echo "  OK: $GEOM"
done
[ "$MISSING" = true ] && exit 1
echo ""

mkdir -p "$OUTPUT_DIR"

run_extraction() {
    local GEOM="$1" GRO="${GEOM_GRO[$1]}"
    local OUT="$OUTPUT_DIR/$GEOM"
    if [ -f "${OUT}.npz" ]; then echo "  $GEOM: SKIP (exists)"; return 0; fi
    local DIR PDB=""
    DIR="$(dirname "$GRO")"
    for n in reopt_cp2k.pdb pes_cp2k.pdb; do [ -f "$DIR/$n" ] && PDB="$DIR/$n" && break; done
    [ -z "$PDB" ] && echo "  $GEOM: ERROR (no CP2K PDB in $DIR)" && return 1
    local INC=""
    [ -d "$TOP_INCLUDE_1" ] && INC="$INC --top-include-dir $TOP_INCLUDE_1"
    [ -d "$TOP_INCLUDE_2" ] && INC="$INC --top-include-dir $TOP_INCLUDE_2"
    echo "  $GEOM: extracting..."
    $PYTHON "$EXTRACT_PY" --point-dir "$DIR" --pdb "$PDB" --gro "$GRO" --top "$TOP_FILE" \
        --charge "$QM_CHARGE" --spin "$QM_SPIN" \
        --mm-cutoff "$MM_CUTOFF_A" --mm-mode "$MM_MODE" \
        --rc1 "${RC1[$GEOM]}" --rc2 "${RC2[$GEOM]}" --output "$OUT" \
        --force-qm-gro $FORCE_QM_GRO $INC 2>&1 && echo "  $GEOM: OK" || echo "  $GEOM: FAILED"
}

for GEOM in $GEOM_ORDER; do run_extraction "$GEOM"; done

echo ""
echo "============================================================"
echo "Interface files written to: $OUTPUT_DIR"
echo "Next: cd ../2_embedding && ./setup_embedding.sh"
echo "============================================================"
