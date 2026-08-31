#!/bin/bash
#
# setup_qmmm_wf_interface.sh
#
# Extract QM/MM data for the correlated-wavefunction embedding: QM coordinates,
# link-atom positions, and an MM point-charge environment, written as .npz/.json
# per geometry.
#
# Output: one subdirectory per geometry, alongside this script.
#
# Usage:
#   ./setup_qmmm_wf_interface.sh              # skips geometries already done
#   ./setup_qmmm_wf_interface.sh --force      # redo everything
#   ./setup_qmmm_wf_interface.sh --centroid   # old per-atom centroid selection

set -e

PYTHON="${PYTHON:-python3}"

# ============================================================================
# PATHS - resolved from this script's own location
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REACTION_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"           # 2_reaction_path
REPO_ROOT="$(cd "${REACTION_DIR}/.." && pwd)"            # repo root
HELPERS="${REACTION_DIR}/scripts/helpers"
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"

CONSTRUCTION_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction"
QM_SELECTION_DIR="${CONSTRUCTION_DIR}/0_qm_selection"
REOPT_DIR="${REACTION_DIR}/2_qmmm_reoptimization"

TOP_FILE="$MOL/build/topol.top"
TOP_DIR="$(dirname "$TOP_FILE")"
QM_NDX="$QM_SELECTION_DIR/qm_index.ndx"

EXTRACT_PY="$HELPERS/extract_qmmm_for_pyscf.py"
MAKEPDB_PY="$HELPERS/make_temp_pdb.py"
MMSHELL_PY="$HELPERS/make_mm_shell.py"

OUTPUT_DIR="$SCRIPT_DIR"

# ============================================================================
# PARAMETERS
# ============================================================================

QM_CHARGE=-1
QM_SPIN=0
MM_CUTOFF_A=15.0

FORCE_QM_GRO="168156 168157 168158"

# MM point-charge selection:
#   shell    - whole residues within MM_CUTOFF_A of the NEAREST QM atom
#   centroid - per-atom sphere about the QM centroid (slices charged residues)
MM_SELECTION="shell"

FORCE=false

# ============================================================================
# GEOMETRIES:  label : source .gro
# ============================================================================
# Each source directory must also contain the run's conf.gro and its
# <run>_cp2k.pdb - the PDB is used only as a column template, and conf.gro to
# calibrate the frame offset between the two.

# Sources are the B3LYP branch of each reoptimization, matching
# setup_free_reoptimization_R.sh, setup_reoptimization_b3lyp.sh and
# setup_free_reoptimization_E.sh. free_E also holds nc26 and PBE variants;
# E_nc28_b3lyp is the one on the reaction path.
GEOMS=(
  "R_free:$REOPT_DIR/free_R/R_b3lyp/reopt.gro"
  "T1_restr:$REOPT_DIR/b3lyp_restrained/T1_restr/reopt.gro"
  "TH_restr:$REOPT_DIR/b3lyp_restrained/TH_restr/reopt.gro"
  "E_free:$REOPT_DIR/free_E/E_nc28_b3lyp/reopt.gro"
)

# ============================================================================

while [[ $# -gt 0 ]]; do
    case "$1" in
        --force)    FORCE=true; shift ;;
        --centroid) MM_SELECTION="centroid"; shift ;;
        --charge)   QM_CHARGE="$2"; shift 2 ;;
        --cutoff)   MM_CUTOFF_A="$2"; shift 2 ;;
        --output)   OUTPUT_DIR="$2"; shift 2 ;;
        --help|-h)  echo "Usage: $0 [--force] [--centroid] [--charge Q] [--cutoff A] [--output DIR]"; exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================================"
echo "QM/MM interface for wavefunction embedding"
echo "============================================================"
echo ""
echo "  QM charge: $QM_CHARGE   spin(2S): $QM_SPIN"
echo "  MM select: $MM_SELECTION (cutoff ${MM_CUTOFF_A} A)"
echo "  Forced QM: $FORCE_QM_GRO"
echo "  Output:    $OUTPUT_DIR"
echo ""

# ============================================================================
# VALIDATE
# ============================================================================

echo "Checking inputs..."
MISSING=false
for f in "$EXTRACT_PY" "$MAKEPDB_PY" "$MMSHELL_PY" "$TOP_FILE" "$QM_NDX"; do
    [ ! -f "$f" ] && echo "  ERROR: $f" && MISSING=true || echo "  OK: $(basename "$f")"
done
for entry in "${GEOMS[@]}"; do
    LABEL="${entry%%:*}"; GRO="${entry#*:}"; DIR=$(dirname "$GRO")
    if [ ! -f "$GRO" ]; then
        echo "  ERROR: $LABEL -> $GRO"; MISSING=true; continue
    fi
    PDB=""
    for n in reopt_cp2k.pdb pes_cp2k.pdb; do
        [ -f "$DIR/$n" ] && PDB="$DIR/$n" && break
    done
    if [ -z "$PDB" ]; then
        echo "  ERROR: $LABEL -> no template _cp2k.pdb in $DIR"; MISSING=true
    elif [ ! -f "$DIR/conf.gro" ]; then
        echo "  ERROR: $LABEL -> no conf.gro in $DIR (needed to calibrate the frame)"; MISSING=true
    else
        echo "  OK: $LABEL"
    fi
done
[ "$MISSING" = true ] && { echo ""; echo "Aborting."; exit 1; }
$PYTHON -c "import numpy" 2>/dev/null || { echo "ERROR: numpy not available to $PYTHON"; exit 1; }
echo ""

mkdir -p "$OUTPUT_DIR"
SUMMARY="$OUTPUT_DIR/extraction_summary.csv"
echo "label,source_gro,n_qm,n_mm,n_links,mm_net_charge,status" > "$SUMMARY"

INC=""
[ -d "$TOP_DIR" ]          && INC="$INC --top-include-dir $TOP_DIR"
[ -d "$TOP_DIR/toppar" ] && INC="$INC --top-include-dir $TOP_DIR/toppar"

OK=0; FAILED=0; SKIPPED=0

# ============================================================================
# EXTRACT
# ============================================================================

for entry in "${GEOMS[@]}"; do
    LABEL="${entry%%:*}"; GRO="${entry#*:}"
    SRC_DIR=$(dirname "$GRO")
    WORK="$OUTPUT_DIR/$LABEL"
    OUT_BASE="$WORK/$LABEL"

    echo "------------------------------------------------------------"
    echo "[$LABEL]"
    echo "  geometry: ${GRO#$REPO_ROOT/}"

    if [ -f "${OUT_BASE}.npz" ] && [ "$FORCE" = false ]; then
        echo "  SKIP: already extracted (use --force)"
        SKIPPED=$((SKIPPED + 1)); continue
    fi

    mkdir -p "$WORK"

    TEMPLATE_PDB=""
    for n in reopt_cp2k.pdb pes_cp2k.pdb; do
        [ -f "$SRC_DIR/$n" ] && TEMPLATE_PDB="$SRC_DIR/$n" && break
    done

    # --- a CP2K PDB that actually holds this geometry ---
    NEW_PDB="$WORK/${LABEL}_temp.pdb"
    echo "  building PDB from $(basename "$TEMPLATE_PDB") + $(basename "$GRO")"
    if ! $PYTHON "$MAKEPDB_PY" \
            --template-pdb "$TEMPLATE_PDB" \
            --template-gro "$SRC_DIR/conf.gro" \
            --target-gro   "$GRO" \
            --output       "$NEW_PDB"; then
        echo "  FAILED: PDB construction"
        echo "$LABEL,${GRO#$REPO_ROOT/},,,,,PDB_BUILD_FAILED" >> "$SUMMARY"
        FAILED=$((FAILED + 1)); continue
    fi

    # --- MM point-charge shell ---
    MM_ARGS=""
    if [ "$MM_SELECTION" = "shell" ]; then
        echo "  building MM shell (whole residues within ${MM_CUTOFF_A} A of any QM atom)"
        if ! $PYTHON "$MMSHELL_PY" \
                --gro "$GRO" --ndx "$QM_NDX" \
                --force-qm-gro $FORCE_QM_GRO \
                --cutoff "$MM_CUTOFF_A" \
                --output "$WORK/mm_shell.ndx"; then
            echo "  FAILED: MM shell construction"
            echo "$LABEL,${GRO#$REPO_ROOT/},,,,,MM_SHELL_FAILED" >> "$SUMMARY"
            FAILED=$((FAILED + 1)); continue
        fi
        MM_ARGS="--mm-ndx $WORK/mm_shell.ndx --mm-group MMshell"
    fi

    # The extractor reads &LINK / ALPHA from <point-dir>/cp2k_opt.inp. Give it a
    # private point-dir holding only the new PDB and that input, so it cannot
    # pick up a stale PDB or a CP2K .out belonging to another run.
    for n in cp2k_opt.inp pes_cp2k.inp; do
        [ -f "$SRC_DIR/$n" ] && cp "$SRC_DIR/$n" "$WORK/cp2k_opt.inp" && break
    done
    if [ ! -f "$WORK/cp2k_opt.inp" ]; then
        echo "  FAILED: no CP2K input (LINK sections) in $SRC_DIR"
        echo "$LABEL,${GRO#$REPO_ROOT/},,,,,NO_CP2K_INP" >> "$SUMMARY"
        FAILED=$((FAILED + 1)); continue
    fi

    # --- extract ---
    # NB: do not pipe into sed here - that would test sed's exit status, not the
    # extractor's, and a failed extraction would be reported as OK.
    if $PYTHON "$EXTRACT_PY" \
            --point-dir "$WORK" \
            --pdb "$NEW_PDB" \
            --top "$TOP_FILE" \
            --charge "$QM_CHARGE" \
            --spin "$QM_SPIN" \
            --mm-cutoff "$MM_CUTOFF_A" $MM_ARGS \
            --force-qm-gro $FORCE_QM_GRO \
            --output "$OUT_BASE" \
            $INC > "$WORK/extract.log" 2>&1; then
        sed 's/^/    /' "$WORK/extract.log"
        INFO=$($PYTHON -c "
import json
with open('${OUT_BASE}.json') as f: m = json.load(f)
g, e, l = m['geometry'], m['mm_environment'], m['link_atoms']
print(f\"{g['n_qm_atoms']},{e['n_mm_atoms']},{l['n_links']},{e['mm_net_charge']:+.3f}\")
" 2>/dev/null || echo ",,,")
        echo "$LABEL,${GRO#$REPO_ROOT/},$INFO,OK" >> "$SUMMARY"
        echo "  OK"
        OK=$((OK + 1))
    else
        sed 's/^/    /' "$WORK/extract.log"
        echo "  FAILED: extraction (see $WORK/extract.log)"
        echo "$LABEL,${GRO#$REPO_ROOT/},,,,,EXTRACT_FAILED" >> "$SUMMARY"
        FAILED=$((FAILED + 1))
    fi
done

# ============================================================================
# VERIFY: do the extracted QM coordinates match the source .gro?
# ============================================================================

echo ""
echo "============================================================"
echo "Verification: extracted QM coordinates vs the source .gro"
echo "============================================================"
$PYTHON - "$OUTPUT_DIR" "${GEOMS[@]}" << 'PYEOF'
import sys, json
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])

def gro(path):
    L = open(path).readlines(); n = int(L[1].split()[0])
    return np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])]
                     for l in L[2:2+n]]) * 10.0

print(f"  {'label':<16s} {'n_qm':>5s} {'n_mm':>7s} {'links':>6s} {'net q':>9s} {'max dev (A)':>12s}")
print("  " + "-" * 62)
bad = 0
for entry in sys.argv[2:]:
    label, target = entry.split(":", 1)
    npz, js = out / label / f"{label}.npz", out / label / f"{label}.json"
    if not npz.exists():
        print(f"  {label:<16s} {'-':>5s} {'-':>7s} {'-':>6s} {'-':>9s} {'not extracted':>12s}")
        continue
    d, meta = np.load(npz), json.load(open(js))
    qm, idx = d["qm_coords_angstrom"], d["qm_gro_indices"]
    G = gro(target)[idx - 1]
    off = np.median(qm - G, axis=0)
    dev = np.abs((qm - G) - off).max()
    bad += dev >= 0.002
    print(f"  {label:<16s} {meta['geometry']['n_qm_atoms']:>5d} "
          f"{meta['mm_environment']['n_mm_atoms']:>7d} "
          f"{meta['link_atoms']['n_links']:>6d} "
          f"{meta['mm_environment']['mm_net_charge']:>+9.3f} {dev:>12.4f}"
          f"{'' if dev < 0.002 else '   <-- MISMATCH'}")
print()
print("  max dev ~0 means the extracted QM coordinates ARE the source .gro.")
print("  net q should be identical across geometries - it then cancels in any")
print("  energy difference along the path.")
if bad:
    print(f"  *** {bad} geometry/geometries do not match their source ***")
PYEOF

echo ""
echo "============================================================"
echo "  Extracted: $OK   Skipped: $SKIPPED   Failed: $FAILED"
echo "  Summary:   ${SUMMARY#$REPO_ROOT/}"
echo "============================================================"
