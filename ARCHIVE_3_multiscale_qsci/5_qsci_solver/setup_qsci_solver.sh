#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# Step 5 — QSCI diagonalization of the qDRIFT bitstrings.
#
# Pools the raw counts from one or more qDRIFT runs, groups them by
# Krylov step, and diagonalizes once per step (not per instance).
# One SLURM job per geometry.
#
# Pooling: by default only 4_qdrift/ is used. To pool repeat runs, set
#   EXTRA_QDRIFT_DIRS="/path/to/other_qdrift_run /path/to/another"
# Each must have the same <GEOM>/raw_counts/ layout.
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$STAGE_DIR/scripts/helpers/common.sh"

PYTHON="${PYTHON:-python3}"

INPUT_ROOT="$STAGE_DIR/3_qdrift_input"     # naive_input.json per geometry
QDRIFT_ROOT="$STAGE_DIR/4_qdrift"          # <GEOM>/raw_counts per geometry
HELPERS="$STAGE_DIR/scripts/helpers"

# Directories to pool. 4_qdrift first, then any extras.
POOL_DIRS=("$QDRIFT_ROOT")
if [ -n "${EXTRA_QDRIFT_DIRS:-}" ]; then
    for d in $EXTRA_QDRIFT_DIRS; do POOL_DIRS+=("$d"); done
fi

# Expansion settings
EXPANSION_N_SAMPLES="${EXPANSION_N_SAMPLES:-1000}"
EXPANSION_EPS="${EXPANSION_EPS:-0.01}"
CLEANUP_THRESHOLD="${CLEANUP_THRESHOLD:-1e-5}"

# SLURM. The solver uses a GPU; adjust the partition and GRES for your site.
GPU_PARTITION="${GPU_PARTITION:-$PARTITION}"
GPU_CPUS="${GPU_CPUS:-4}"
GPU_MEM="${GPU_MEM:-32G}"
GPU_GRES="${GPU_GRES:-gpu:1}"
SLURM_EXCLUDE="${SLURM_EXCLUDE:-}"          # e.g. "node[15-17]"

echo "Step 5: QSCI diagonalization"
echo "  pooling ${#POOL_DIRS[@]} qDRIFT run(s)"
for d in "${POOL_DIRS[@]}"; do echo "    $d"; done
echo ""

SUBMIT_ALL="$SCRIPT_DIR/submit_all.sh"
printf '#!/bin/bash\nset -e\n' > "$SUBMIT_ALL"
N_JOBS=0

for GEOM in $GEOM_ORDER; do
    INPUT_DIR="$INPUT_ROOT/$GEOM"
    if [ ! -f "$INPUT_DIR/naive_input.json" ]; then
        echo "  $GEOM: SKIP (no naive_input.json — run 3_qdrift_input first)"
        continue
    fi

    # collect every counts dir that actually exists
    COUNTS_ARGS=""
    N_SRC=0
    for d in "${POOL_DIRS[@]}"; do
        C="$d/$GEOM/raw_counts"
        if [ -f "$C/qdrift_info.json" ]; then
            COUNTS_ARGS="$COUNTS_ARGS \"$C\""
            N_SRC=$((N_SRC + 1))
        fi
    done
    if [ "$N_SRC" -eq 0 ]; then
        echo "  $GEOM: SKIP (no qdrift_info.json — run 4_qdrift first)"
        continue
    fi

    OUT_DIR="$SCRIPT_DIR/$GEOM"
    mkdir -p "$OUT_DIR"

    cat > "$OUT_DIR/run.slurm" << SEOF
#!/bin/bash
#SBATCH --job-name=qsci_${GEOM}
#SBATCH --partition=${GPU_PARTITION}
#SBATCH --cpus-per-task=${GPU_CPUS}
#SBATCH --mem=${GPU_MEM}
#SBATCH --gres=${GPU_GRES}
$([ -n "$SLURM_EXCLUDE" ] && echo "#SBATCH --exclude=${SLURM_EXCLUDE}")
#SBATCH --output=${OUT_DIR}/slurm_%j.out
#SBATCH --error=${OUT_DIR}/slurm_%j.err

# Load your CUDA / Python environment here.

echo "QSCI: ${GEOM}  (pooling ${N_SRC} qDRIFT run(s))"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU visible"

${PYTHON} ${SCRIPT_DIR}/run_qsci_solver.py \\
    --counts-dirs${COUNTS_ARGS} \\
    --input-dir "${INPUT_DIR}" \\
    --output-dir "${OUT_DIR}" \\
    --scripts-dir "${HELPERS}" \\
    --expansion-n-samples ${EXPANSION_N_SAMPLES} \\
    --expansion-eps ${EXPANSION_EPS} \\
    --cleanup-threshold ${CLEANUP_THRESHOLD}
SEOF

    chmod +x "$OUT_DIR/run.slurm"
    echo "cd \"$OUT_DIR\" && sbatch run.slurm && cd - > /dev/null" >> "$SUBMIT_ALL"
    echo "  $GEOM: $N_SRC source(s) -> $OUT_DIR/run.slurm"
    N_JOBS=$((N_JOBS + 1))
done

chmod +x "$SUBMIT_ALL"
echo ""
echo "  $N_JOBS job(s). Submit with: bash $SUBMIT_ALL"
echo "  Per geometry: results_plain.csv, results_expansion.csv, qsci_run_info.json"
