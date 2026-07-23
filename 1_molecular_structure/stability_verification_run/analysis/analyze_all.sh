#!/bin/bash
set -e
cd "$(dirname "$0")"     # analysis folder

# --- Software environment (edit for your site) ---
#     e.g.  module load gromacs

echo "=================================================================="
echo "Combined MD Analysis"
echo "=================================================================="
echo ""

# Check completeness
for run in run_1 run_2 run_3; do
    if [ -f "$run/nh_distance/nh_dist.xvg" ]; then
        echo "  $run: OK"
    else
        echo "  $run: INCOMPLETE"
    fi
done
echo ""

# Combined plots
echo "Generating combined plots..."
python3 scripts/plot_combined.py \
    --run-dirs run_1 run_2 run_3 \
    --run-labels run_1 run_2 run_3 \
    --output-dir combined_analysis/plots

# Collect all candidate geometries
echo ""
echo "Collecting geometries..."
mkdir -p combined_analysis/geometries
for run in run_1 run_2 run_3; do
    for gro in "$run"/geometries/*.gro; do
        [ -f "$gro" ] || continue
        base=$(basename "$gro" .gro)
        cp "$gro" "combined_analysis/geometries/${run}_${base}.gro"
    done
done

# Collect summaries
echo ""
echo "=================================================================="
echo "PER-RUN SUMMARIES"
echo "=================================================================="
for run in run_1 run_2 run_3; do
    if [ -f "$run/geometries/summary.txt" ]; then
        echo ""
        echo "=== $run ==="
        cat "$run/geometries/summary.txt"
    fi
done

# Collect recommendations
echo ""
echo "=================================================================="
echo "RECOMMENDATIONS"
echo "=================================================================="
for run in run_1 run_2 run_3; do
    if [ -f "$run/geometries/summary.txt" ]; then
        rec=$(grep "RECOMMENDED\|No ideal" "$run/geometries/summary.txt" 2>/dev/null || echo "  N/A")
        echo "  $run: $rec"
    fi
done

echo ""
echo "=================================================================="
echo "All outputs in: combined_analysis/"
echo "  plots/       — combined overlay plots"
echo "  geometries/  — all candidate .gro files"
echo "=================================================================="
