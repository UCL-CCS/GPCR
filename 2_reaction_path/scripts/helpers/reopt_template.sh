#!/bin/bash

#SBATCH -J __JOB_NAME__
#SBATCH -p wolpy
#SBATCH -x wolpy[02-05]
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=0
#SBATCH --chdir=__WORK_DIR__

echo "========================================"
echo "GROMACS-CP2K Reoptimization (DZVP v8)"
echo "========================================"
echo "Job:        __JOB_NAME__"
echo "Point:      __POINT_NAME__"
echo "Type:       __JOB_TYPE__"
echo "Source:     __INPUT_GRO__"
echo "Host:       $(hostname)"
echo "Start:      $(date)"
echo "Dir:        $(pwd)"
echo ""

# ============================================================================
# Environment
# ============================================================================

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PYTHON="${PYTHON:-python3}"

# ============================================================================
# Check input
# ============================================================================

if [ ! -f "reopt.tpr" ]; then
    echo "ERROR: reopt.tpr not found!"
    echo "STATUS: FAILED - missing tpr" > status.txt
    exit 1
fi

# ============================================================================
# Run mdrun (QM/MM __JOB_TYPE__)
# ============================================================================

echo "Running mdrun (QM/MM __JOB_TYPE__)..."

gmx_mpi_d mdrun \
    -ntomp ${OMP_NUM_THREADS} \
    -deffnm reopt \
    2>&1 | tee logs/mdrun.log

MDRUN_EXIT=$?

# ============================================================================
# Check results and extract energy
# ============================================================================

if [ -f reopt.edr ]; then
    # Extract final energy via gmx energy
    TMP_XVG=$(mktemp /tmp/energy_XXXXXX.xvg)
    echo "Potential" | gmx_mpi_d energy -f reopt.edr -o "$TMP_XVG" 2>/dev/null
    ENERGY=$(grep -v "^[#@]" "$TMP_XVG" | tail -1 | awk '{print $2}')
    NSTEPS=$(grep -v "^[#@]" "$TMP_XVG" | wc -l)
    rm -f "$TMP_XVG"

    # Also extract CP2K QMMM energy (last occurrence)
    CP2K_OUT=""
    for f in reopt_cp2k.out pes_cp2k.out; do
        [ -f "$f" ] && CP2K_OUT="$f" && break
    done
    CP2K_E=""
    if [ -n "$CP2K_OUT" ]; then
        CP2K_E=$(grep "Total FORCE_EVAL ( QMMM )" "$CP2K_OUT" | tail -1 | awk '{print $NF}')
    fi

    echo ""
    echo "STATUS: COMPLETED (exit code: $MDRUN_EXIT)"
    echo "GROMACS Potential: $ENERGY kJ/mol  ($NSTEPS steps)"
    [ -n "$CP2K_E" ] && echo "CP2K QMMM energy: $CP2K_E Ha"

    # Write status file
    cat > status.txt << STAT
STATUS: COMPLETED
ENERGY_KJMOL: $ENERGY
NSTEPS: $NSTEPS
CP2K_ENERGY_HA: ${CP2K_E:-N/A}
POINT: __POINT_NAME__
TYPE: __JOB_TYPE__
STAT

    echo "$ENERGY" > final_energy.txt

    # ============================================================================
    # Plot convergence
    # ============================================================================
    PLOT_SCRIPT="__SCRIPT_DIR__/plot_convergence.py"
    if [ -f "$PLOT_SCRIPT" ]; then
        echo ""
        echo "Plotting convergence..."
        $PYTHON "$PLOT_SCRIPT" . --labels "__POINT_NAME__" --output convergence.png --gmx gmx_mpi_d 2>&1 || \
            echo "  WARNING: convergence plot failed (non-fatal)"
    fi

else
    echo "ERROR: mdrun failed - no .edr output"
    echo "STATUS: FAILED - mdrun (exit: $MDRUN_EXIT)" > status.txt
    exit 1
fi

echo ""
echo "========================================"
echo "Finished: $(date)"
echo "========================================"
