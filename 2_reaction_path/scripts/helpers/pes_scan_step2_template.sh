#!/bin/bash

#SBATCH -J __JOB_NAME__
#SBATCH -p wolpy
#SBATCH --nodelist=wolpy[02-05]
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=0
#SBATCH --chdir=__WORK_DIR__

echo "========================================"
echo "GROMACS-CP2K PES Scan Step 2: T1→TH (v9)"
echo "========================================"
echo "Job:         __JOB_NAME__"
echo "RC1 (H→N):   __RC1__ nm (__RC1_A__ Å)  [SCANNED]"
echo "RC2 (C-O):   __RC2_HOLD__ nm (__RC2_HOLD_A__ Å)  [HELD]"
echo "RC3 (N-H):   __RC3_HOLD__ nm (__RC3_HOLD_A__ Å)  [HELD]"
echo "Point:       __POINT_IDX__ / __N_POINTS__"
echo "Input from:  __INPUT_SOURCE__"
echo "Host:        $(hostname)"
echo "Start:       $(date)"
echo "Dir:         $(pwd)"
echo ""

# ============================================================================
# Environment
# ============================================================================

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

# ============================================================================
# Copy input geometry from previous point (sequential chain)
# ============================================================================

INPUT_GRO="__INPUT_GRO__"

if [ ! -f "$INPUT_GRO" ]; then
    echo "ERROR: Input geometry not found: $INPUT_GRO"
    echo "STATUS: FAILED - missing input" > status.txt
    exit 1
fi

echo "Using input geometry: $INPUT_GRO"
echo ""

# ============================================================================
# Run grompp (prepare TPR)
# ============================================================================

echo "Running grompp..."
mkdir -p logs

gmx_mpi_d grompp \
    -f pes.mdp \
    -c "$INPUT_GRO" \
    -p __TOPOL__ \
    -n __INDEX__ \
    -o pes.tpr \
    -qmi cp2k_opt.inp \
    -maxwarn 3 \
    2>&1 | tee logs/grompp.log

if [ ! -f pes.tpr ]; then
    echo "ERROR: grompp failed!"
    echo "STATUS: FAILED - grompp" > status.txt
    exit 1
fi

# ============================================================================
# Run mdrun (QM/MM minimization)
# ============================================================================

echo ""
echo "Running mdrun (QM/MM minimization)..."

gmx_mpi_d mdrun \
    -ntomp ${OMP_NUM_THREADS} \
    -deffnm pes \
    2>&1 | tee logs/mdrun.log

# ============================================================================
# Check results and extract energy
# ============================================================================

if [ -f pes.gro ]; then
    # Extract final energy
    ENERGY=$(grep "Potential Energy" pes.log | tail -1 | awk '{print $4}')
    
    echo ""
    echo "STATUS: COMPLETED"
    echo "ENERGY: $ENERGY kJ/mol"
    
    # Write status file
    echo "STATUS: COMPLETED" > status.txt
    echo "ENERGY: $ENERGY" >> status.txt
    echo "RC1_NM: __RC1__" >> status.txt
    echo "RC1_A: __RC1_A__" >> status.txt
    echo "RC2_HOLD_NM: __RC2_HOLD__" >> status.txt
    echo "RC2_HOLD_A: __RC2_HOLD_A__" >> status.txt
    echo "RC3_HOLD_NM: __RC3_HOLD__" >> status.txt
    echo "RC3_HOLD_A: __RC3_HOLD_A__" >> status.txt
else
    echo "ERROR: mdrun failed - no output geometry"
    echo "STATUS: FAILED - mdrun" > status.txt
    exit 1
fi

echo ""
echo "========================================"
echo "Finished: $(date)"
echo "========================================"
