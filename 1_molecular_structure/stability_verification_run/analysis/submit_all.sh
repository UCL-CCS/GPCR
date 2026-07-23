#!/bin/bash
cd "$(dirname "$0")"     # analysis folder
for run in run_1 run_2 run_3; do
  mkdir -p "${run}/logs"
  echo "Submitting ${run}..."
  sbatch "${run}/run_analysis.sbatch"
done
echo ""
echo "Monitor: squeue -u $(whoami)"
echo "Status:  ./check_status.sh"
echo "After:   ./analyze_all.sh"
