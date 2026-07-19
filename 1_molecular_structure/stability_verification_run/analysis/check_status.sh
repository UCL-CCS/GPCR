#!/bin/bash
cd "$(dirname "$0")"     # analysis folder
echo "=================================================================="
echo "Analysis Status"
echo "=================================================================="
printf "%-10s %-8s %-8s %-10s %-10s %-8s\n" "Run" "Basic" "NH" "Water" "Geom" "Plots"
echo "--------------------------------------------------------------"
for run in run_1 run_2 run_3; do
    b="-"; n="-"; w="-"; g="-"; p="-"
    [ -f "$run/basic/rmsd.xvg" ] && b="OK"
    [ -f "$run/nh_distance/nh_dist.xvg" ] && n="OK"
    [ -f "$run/water_network/cn_Leu_O.xvg" ] && w="OK"
    [ -f "$run/geometries/summary.txt" ] && g="OK"
    [ -f "$run/plots/overview.png" ] && p="OK"
    printf "%-10s %-8s %-8s %-10s %-10s %-8s\n" "$run" "$b" "$n" "$w" "$g" "$p"
done
echo "=================================================================="
