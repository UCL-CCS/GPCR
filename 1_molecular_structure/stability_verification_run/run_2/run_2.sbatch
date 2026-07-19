#!/bin/bash
# ============================================================
#  SLURM resources — cluster-specific
# ============================================================
#SBATCH -J md_stability_run2
#SBATCH -o %x_%j.out
#SBATCH -e %x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=0
#SBATCH --gres=gpu:1

set -e
set -o pipefail

# ------------------------------------------------------------
#  Submit from the stability folder:
#      cd <stability>; sbatch submission/run_2.sbatch
#  SLURM_SUBMIT_DIR is then the stability folder; when run directly, the
#  location is resolved from this script's path (submission/ -> stability).
# ------------------------------------------------------------
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  RUN_DIR="${SLURM_SUBMIT_DIR}"
else
  RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

REPLICA_DIR="${RUN_DIR}/run_2"
mkdir -p "${REPLICA_DIR}"
cd "${REPLICA_DIR}"

echo "----------------------------------------"
echo "GROMACS MD: minimization, equilibration, production"
echo "Stability folder: ${RUN_DIR}"
echo "Replica output:   ${REPLICA_DIR}"
echo "Host:             $(hostname)"
echo "Start:            $(date)"
echo "----------------------------------------"

# ------------------------------------------------------------
#  Inputs
# ------------------------------------------------------------
BUILD_DIR="${RUN_DIR}/build"
MDP_DIR="${RUN_DIR}/mdp"

STRUCTURE_GRO="${BUILD_DIR}/step5_input.gro"
INDEX_NDX="${BUILD_DIR}/index.ndx"
TOPOL_TOP="${BUILD_DIR}/topol.top"

MDP_MIN="${MDP_DIR}/step6.0_minimization.mdp"
MDP_EQ1="${MDP_DIR}/step6.1_equilibration.mdp"
MDP_EQ_TPL="${MDP_DIR}/step6.%d_equilibration.mdp"   # steps 2-6
MDP_PROD="${MDP_DIR}/step7_production.mdp"

# Trajectory outputs are written under the replica folder

# ------------------------------------------------------------
#  Software environment (edit for your site)
#      e.g.  module load gromacs
# ------------------------------------------------------------

echo "Using gmx: $(command -v gmx)"
gmx --version | head -n 5
echo ""

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

GMX=gmx

# ------------------------------------------------------------
#  Minimization
# ------------------------------------------------------------
mkdir -p minimisation
cd minimisation
$GMX grompp -f "$MDP_MIN" -o step6.0_minimization.tpr -c "$STRUCTURE_GRO" -r "$STRUCTURE_GRO" -p "$TOPOL_TOP" -n "$INDEX_NDX"
srun --ntasks=1 --cpus-per-task="$OMP_NUM_THREADS" --cpu-bind=cores \
  $GMX mdrun -v -ntmpi 1 -ntomp "$OMP_NUM_THREADS" -deffnm step6.0_minimization
cd ..

# ------------------------------------------------------------
#  Equilibration (step6.1 through step6.6)
# ------------------------------------------------------------
mkdir -p equilibration
cd equilibration
$GMX grompp -f "$MDP_EQ1" -o step6.1_equilibration.tpr -c ../minimisation/step6.0_minimization.gro -r "$STRUCTURE_GRO" -p "$TOPOL_TOP" -n "$INDEX_NDX"
srun --ntasks=1 --cpus-per-task="$OMP_NUM_THREADS" --cpu-bind=cores \
  $GMX mdrun -v -ntmpi 1 -ntomp "$OMP_NUM_THREADS" -deffnm step6.1_equilibration

for step in {2..6}; do
  prev_step=$((step - 1))
  MDP_EQ=$(printf "$MDP_EQ_TPL" "$step")
  $GMX grompp -f "$MDP_EQ" -o "step6.${step}_equilibration.tpr" -c "step6.${prev_step}_equilibration.gro" -r "$STRUCTURE_GRO" -p "$TOPOL_TOP" -n "$INDEX_NDX"
  srun --ntasks=1 --cpus-per-task="$OMP_NUM_THREADS" --cpu-bind=cores \
    $GMX mdrun -v -ntmpi 1 -ntomp "$OMP_NUM_THREADS" -deffnm "step6.${step}_equilibration"
done
cd ..

# ------------------------------------------------------------
#  Production
# ------------------------------------------------------------
mkdir -p production
cd production
$GMX grompp -f "$MDP_PROD" -o step7_1.tpr -c ../equilibration/step6.6_equilibration.gro -p "$TOPOL_TOP" -n "$INDEX_NDX"
srun --ntasks=1 --cpus-per-task="$OMP_NUM_THREADS" --cpu-bind=cores \
  $GMX mdrun -v -s step7_1.tpr -deffnm step7_1
cd ..

echo ""
echo "Finished: $(date)"
