#!/bin/bash
#
# Step 08a — build qDRIFT inputs from the embedding outputs.
# For each geometry, reads spin_integrals.h5 + H_std.json + H_emb.json from
# 2_embedding/<GEOM>/<REGION>/ and writes naive_input.json into <GEOM>/ here.
#
#   Hq_emb -> qDRIFT circuit sampling (embedded potential -> better bitstrings)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HELPERS="${STAGE_DIR}/scripts/helpers"

# Load the python environment for your site (edit as needed).
PYTHON="${PYTHON:-python3}"

EMB_DIR="${STAGE_DIR}/2_embedding"
REGION="9atom_2p"                 # active region used for the QPU runs
PREP_MODE="naive"                 # naive | numberpreserving | both
GEOMETRIES=(R_restr T1_restr TH_restr E_restr)

echo "============================================================"
echo "Step 08a: qDRIFT input preparation"
echo "============================================================"
echo "  Embeddings: $EMB_DIR   (region: $REGION)"
echo "  Mode:       $PREP_MODE"
echo ""

for GEOM in "${GEOMETRIES[@]}"; do
    SRC="$EMB_DIR/$GEOM/$REGION"
    GEOM_DIR="$SCRIPT_DIR/$GEOM"
    H5="$SRC/spin_integrals.h5"
    HSTD="$SRC/H_std.json"
    HEMB="$SRC/H_emb.json"

    if [ ! -f "$H5" ] || [ ! -f "$HSTD" ]; then
        echo "  $GEOM: SKIP (embedding output missing in $SRC)"
        continue
    fi
    mkdir -p "$GEOM_DIR"
    echo "  $GEOM: preparing..."
    $PYTHON "$SCRIPT_DIR/prepare_qdrift_input.py" \
        --h5 "$H5" --h-std "$HSTD" --h-emb "$HEMB" \
        --output-dir "$GEOM_DIR" --mode "$PREP_MODE" \
        && echo "  $GEOM: OK" || echo "  $GEOM: FAILED"
done

echo ""
echo "Next: cd ../4_qdrift && ./setup_qdrift_runs.sh"
