#!/bin/bash
# ============================================================
#  SLURM resources — cluster-specific
# ============================================================
#SBATCH -J md_analysis_run_3
#SBATCH -o run_3/logs/%x_%j.out
#SBATCH -e run_3/logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=0

set -e
set -o pipefail

# Submit from the analysis folder:  cd <stability>/analysis; sbatch run_3/run_analysis.sbatch
RUN="run_3"
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  ANALYSIS_DIR="${SLURM_SUBMIT_DIR}"
else
  ANALYSIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
STAB_DIR="$(cd "${ANALYSIS_DIR}/.." && pwd)"

PROD_DIR="${STAB_DIR}/${RUN}/production"   # production trajectory (gitignored)
RUN_DIR="${ANALYSIS_DIR}/${RUN}"          # analysis outputs for this run
SCRIPTS_DIR="${ANALYSIS_DIR}/scripts"

TPR="${PROD_DIR}/step7_1.tpr"
XTC="${PROD_DIR}/step7_1.xtc"
EDR="${PROD_DIR}/step7_1.edr"
GMX="gmx"

echo "=================================================================="
echo "MD Analysis: ${RUN}"
echo "Host: $(hostname)  Start: $(date)"
echo "=================================================================="

# --- Software environment (edit for your site) ---
#     e.g.  module load gromacs

mkdir -p "${RUN_DIR}"/{basic,nh_distance,water_network,geometries,plots,logs}

# ================================================================
# 1. Basic analyses
# ================================================================
echo ""
echo "--- Step 1: Basic analyses ---"

echo "1 1" | $GMX rms -s "$TPR" -f "$XTC"     -o "$RUN_DIR/basic/rmsd.xvg" -dt 100
echo "  RMSD done"

echo -e "11 0\nq" | $GMX energy -f "$EDR"     -o "$RUN_DIR/basic/energy.xvg"
echo "  Energy done"

echo -e "15 0\nq" | $GMX energy -f "$EDR"     -o "$RUN_DIR/basic/temperature.xvg"
echo "  Temperature done"

echo -e "16 0\nq" | $GMX energy -f "$EDR"     -o "$RUN_DIR/basic/pressure.xvg"
echo "  Pressure done"

# ================================================================
# 2. NH distance
# ================================================================
echo ""
echo "--- Step 2: ND1-HG1 distance ---"

$GMX distance -s "$TPR" -f "$XTC"     -select 'resname HSE and resnr 381 and atomname ND1 plus resname THR and resnr 383 and atomname HG1'     -oall "$RUN_DIR/nh_distance/nh_dist.xvg"
echo "  NH distance done"

# ================================================================
# 3. Water network
# ================================================================
echo ""
echo "--- Step 3: Water network analysis ---"

bash "${SCRIPTS_DIR}/water_network_analysis.sh" \
    --tpr "$TPR" --xtc "$XTC" \
    --output-dir "$RUN_DIR/water_network" \
    --gmx "$GMX" \
    --dt 1000 \
    --water-cutoff 0.35 \
    --rdf-cutoff 0.80 \
    --water-resname TIP3 \
    --water-atomname OH2 \
    --his-resnr 381 \
    --leu-resnr 382 \
    --thr-resnr 383

# ================================================================
# 4-5. Geometry extraction + GROMOS clustering + analysis
# ================================================================
echo ""
echo "--- Step 4-5: Geometry extraction & analysis ---"

bash "${SCRIPTS_DIR}/extract_and_analyze_geometries.sh" \
    --tpr "$TPR" --xtc "$XTC" \
    --nh-xvg "$RUN_DIR/nh_distance/nh_dist.xvg" \
    --output-dir "$RUN_DIR/geometries" \
    --gmx "$GMX"

# ================================================================
# 6. Per-run plots
# ================================================================
echo ""
echo "--- Step 6: Plots ---"

python3 "${SCRIPTS_DIR}/plot_per_run.py" \
    --run-dir "$RUN_DIR" \
    --output-dir "$RUN_DIR/plots"

echo ""
echo "=================================================================="
echo "${RUN} analysis complete: $(date)"
echo "=================================================================="
