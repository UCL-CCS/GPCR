#!/bin/bash
#
# Step 08b — set up the naive (JW-encoded) qDRIFT QPU runs.
# One SLURM job per geometry; each reads naive_input.json from 3_qdrift_input/
# and writes raw bitstring counts. QSCI diagonalization of those counts (using
# H_std) is done afterwards in the analysis notebook.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load the python environment (cudaq) for your site (edit as needed).
PYTHON="${PYTHON:-python3}"

INPUT_DIR="${STAGE_DIR}/3_qdrift_input"
GEOMETRIES=(R_restr T1_restr TH_restr E_restr)

# ── qDRIFT parameters ──
T_TOTAL=1.0             # total Hamiltonian evolution time
N_STEPS=20              # number of time steps
N_INSTANCES=10          # qDRIFT circuit instances per step
SHOTS=100000            # measurement shots per instance
N_SAMPLES=10            # fixed N per instance (overrides EPS if set)
EPS=""                  # accepted qDRIFT error (used if N_SAMPLES is empty)
N_QUBITS=52

# ── QPU backend. The endpoint is site-specific and is NOT stored in the repo:
#    export QPU_URL=http://<host>:<port>   before running this script.
QPU_TARGET="iqm"
QPU_URL="${QPU_URL:?set QPU_URL to your QPU endpoint, e.g. export QPU_URL=http://<host>:<port>}"

# ── SLURM ──
PARTITION="sap,wolpy,genoa,ice"; CPUS=8; MEM="0"; TIME="24:00:00"

echo "============================================================"
echo "Step 08b: qDRIFT QPU runs (naive / JW)"
echo "============================================================"
echo "  Inputs:  $INPUT_DIR"
echo "  QPU:     $QPU_TARGET @ $QPU_URL"
echo "  Params:  t=$T_TOTAL steps=$N_STEPS inst=$N_INSTANCES shots=$SHOTS"
echo ""

SUBMIT_ALL="$SCRIPT_DIR/submit_all.sh"
echo '#!/bin/bash' > "$SUBMIT_ALL"
echo 'cd "$(dirname "$0")"' >> "$SUBMIT_ALL"

for GEOM in "${GEOMETRIES[@]}"; do
    INPUT_JSON="$INPUT_DIR/$GEOM/naive_input.json"
    if [ ! -f "$INPUT_JSON" ]; then
        echo "  $GEOM: SKIP (no naive_input.json — run 3_qdrift_input first)"
        continue
    fi
    RUN_DIR="$SCRIPT_DIR/$GEOM"
    mkdir -p "$RUN_DIR/raw_counts"

    cat > "$RUN_DIR/run.slurm" << SEOF
#!/bin/bash
#SBATCH --job-name=qdrift_${GEOM}
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=${CPUS} --mem=${MEM}
#SBATCH --time=${TIME}
#SBATCH --output=${RUN_DIR}/slurm_%j.out
#SBATCH --error=${RUN_DIR}/slurm_%j.err
# Load the python environment (cudaq) for your site (edit as needed).
echo "qDRIFT (naive): ${GEOM}"
echo "Started: \$(date), Host: \$(hostname)"

${PYTHON} ${SCRIPT_DIR}/run_qdrift_naive.py \\
    --input "${INPUT_JSON}" \\
    --output-dir "${RUN_DIR}/raw_counts" \\
    --t-total ${T_TOTAL} \\
    ${N_SAMPLES:+--n-samples ${N_SAMPLES}} \\
    ${EPS:+--eps ${EPS}} \\
    --n-steps ${N_STEPS} \\
    --n-instances ${N_INSTANCES} \\
    --shots ${SHOTS} \\
    --n-qubits ${N_QUBITS} \\
    --qpu-target ${QPU_TARGET} \\
    --qpu-url ${QPU_URL}

echo "Finished: \$(date)"
SEOF
    chmod +x "$RUN_DIR/run.slurm"
    echo "echo \"  ${GEOM}:\"; sbatch \"${GEOM}/run.slurm\"" >> "$SUBMIT_ALL"
    echo "  $GEOM: job ready"
done

chmod +x "$SUBMIT_ALL"
echo ""
echo "  cd $SCRIPT_DIR && ./submit_all.sh"
