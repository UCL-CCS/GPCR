#!/bin/bash
#===============================================================================
# water_network_analysis.sh
#
# Trimmed water network analysis around the GPS triad.
# Runs RDF/coordination numbers, water bridges, mindist, disulfide check.
#
# Usage (called by per-run sbatch):
#   bash water_network_analysis.sh \
#       --tpr topol.tpr --xtc md.xtc \
#       --output-dir water_network/ --gmx gmx
#===============================================================================

set -e

# ============================================================================
# Defaults
# ============================================================================
GMX="gmx"
DT=1000
WATER_CUTOFF=0.35
RDF_CUTOFF=0.80
WATER_RESNAME="TIP3"
WATER_ATOMNAME="OH2"

HIS_RESNR=381
LEU_RESNR=382
THR_RESNR=383

# NOTE: hardcoded for this system. Keep this candidate list in sync with the
#       `candidates` list in plot_combined.py.
CANDIDATES=(
    "ALA:364"
    "VAL:322"
    "TYR:384"
    "CYM:366"
    "CYM:379"
)

# ============================================================================
# Parse arguments (override defaults)
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --tpr)            TPR="$2"; shift 2 ;;
        --xtc)            XTC="$2"; shift 2 ;;
        --output-dir)     OUT_DIR="$2"; shift 2 ;;
        --gmx)            GMX="$2"; shift 2 ;;
        --dt)             DT="$2"; shift 2 ;;
        --water-cutoff)   WATER_CUTOFF="$2"; shift 2 ;;
        --rdf-cutoff)     RDF_CUTOFF="$2"; shift 2 ;;
        --water-resname)  WATER_RESNAME="$2"; shift 2 ;;
        --water-atomname) WATER_ATOMNAME="$2"; shift 2 ;;
        --his-resnr)      HIS_RESNR="$2"; shift 2 ;;
        --leu-resnr)      LEU_RESNR="$2"; shift 2 ;;
        --thr-resnr)      THR_RESNR="$2"; shift 2 ;;
        --candidates)     IFS=',' read -ra CANDIDATES <<< "$2"; shift 2 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

if [ -z "$TPR" ] || [ -z "$XTC" ] || [ -z "$OUT_DIR" ]; then
    echo "Usage: $0 --tpr FILE --xtc FILE --output-dir DIR [options]"
    exit 1
fi

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

echo ""
echo "========================================================================"
echo "WATER NETWORK ANALYSIS"
echo "========================================================================"
echo "  TPR:        $TPR"
echo "  XTC:        $XTC"
echo "  DT:         ${DT} ps"
echo "  Cutoff:     ${WATER_CUTOFF} nm"
echo "  Candidates: ${CANDIDATES[*]}"
echo ""

# ============================================================================
# Step 1: Build index groups
# ============================================================================
echo "--- Building index groups ---"

NDX_FILE="water_network.ndx"

cat > selections.dat << EOF
"His_ND1" resid ${HIS_RESNR} and name ND1;
"His_NE2" resid ${HIS_RESNR} and name NE2;
"Leu_C" resid ${LEU_RESNR} and name C;
"Leu_O" resid ${LEU_RESNR} and name O;
"Leu_N" resid ${LEU_RESNR} and name N;
"Thr_OG1" resid ${THR_RESNR} and (name OG1 or name OG);
"Thr_N" resid ${THR_RESNR} and name N;
"GPS_reaction_center" (resid ${HIS_RESNR} and name ND1 NE2 CE1) or (resid ${LEU_RESNR} and name C O N) or (resid ${THR_RESNR} and (name OG1 or name OG or name CB));
"water_OW" resname ${WATER_RESNAME} and name ${WATER_ATOMNAME};
EOF

for cand in "${CANDIDATES[@]}"; do
    resname=$(echo "$cand" | cut -d: -f1)
    resnr=$(echo "$cand" | cut -d: -f2)
    safename="${resname}${resnr}"
    cat >> selections.dat << EOF
"${safename}_all" resid ${resnr} and resname ${resname};
"${safename}_polar" resid ${resnr} and resname ${resname} and (name "N*" or name "O*" or name "S*");
EOF
done

$GMX select -s "$TPR" -selrpos atom \
    -sf selections.dat -on "$NDX_FILE" || {
    echo "ERROR: gmx select failed"
    exit 1
}
echo "  Index file: $NDX_FILE"

# ============================================================================
# Step 2: RDF + coordination number around GPS atoms
# ============================================================================
echo ""
echo "--- RDF + coordination number ---"

for ref_name in "Leu_O" "Leu_N" "Thr_OG1" "His_ND1"; do
    $GMX rdf -s "$TPR" -f "$XTC" -n "$NDX_FILE" \
        -ref "$ref_name" -sel "water_OW" \
        -o "rdf_${ref_name}.xvg" \
        -cn "cn_${ref_name}.xvg" \
        -rmax "$RDF_CUTOFF" -dt "$DT" \
        -selrpos atom -seltype atom \
        && echo "  RDF: $ref_name" || echo "  WARN: $ref_name failed"
done

# ============================================================================
# Step 3: Water coordination count over time
# ============================================================================
echo ""
echo "--- Water contacts over time ---"

for ref_name in "Leu_O" "Leu_N" "Thr_OG1" "His_ND1"; do
    $GMX mindist -s "$TPR" -f "$XTC" -n "$NDX_FILE" \
        -on "ncontacts_water_${ref_name}.xvg" \
        -d "$WATER_CUTOFF" -dt "$DT" \
        << EOF
${ref_name}
water_OW
EOF
    echo "  contacts: $ref_name"
done

# ============================================================================
# Step 4: Mindist candidates to GPS
# ============================================================================
echo ""
echo "--- Candidate mindist to GPS ---"

for cand in "${CANDIDATES[@]}"; do
    resname=$(echo "$cand" | cut -d: -f1)
    resnr=$(echo "$cand" | cut -d: -f2)
    safename="${resname}${resnr}"

    $GMX mindist -s "$TPR" -f "$XTC" -n "$NDX_FILE" \
        -od "mindist_${safename}_gps.xvg" \
        -d "$WATER_CUTOFF" -dt "$DT" \
        << EOF
${safename}_all
GPS_reaction_center
EOF
    echo "  mindist: $safename"
done

# ============================================================================
# Step 5: Water bridge persistence
# ============================================================================
echo ""
echo "--- Water bridge persistence ---"

for cand in "${CANDIDATES[@]}"; do
    resname=$(echo "$cand" | cut -d: -f1)
    resnr=$(echo "$cand" | cut -d: -f2)
    safename="${resname}${resnr}"

    cat > "bridge_sel_${safename}.dat" << EOF
"bridging_${safename}" (resname ${WATER_RESNAME} and name ${WATER_ATOMNAME}) and within ${WATER_CUTOFF} of group "GPS_reaction_center" and within ${WATER_CUTOFF} of group "${safename}_polar";
EOF

    $GMX select -s "$TPR" -f "$XTC" -n "$NDX_FILE" \
        -sf "bridge_sel_${safename}.dat" \
        -os "bridge_count_${safename}.xvg" \
        -dt "$DT" -selrpos atom -seltype atom \
        && echo "  bridge: $safename" || echo "  WARN: $safename bridge failed"
done

# ============================================================================
# Step 6: Disulfide check
# ============================================================================
echo ""
echo "--- Disulfide check ---"

if grep -q "CYM366_polar" "$NDX_FILE" && grep -q "CYM379_polar" "$NDX_FILE"; then
    $GMX mindist -s "$TPR" -f "$XTC" -n "$NDX_FILE" \
        -od "mindist_cym366_cym379.xvg" \
        -dt "$DT" << EOF
CYM366_polar
CYM379_polar
EOF

    if [ -f "mindist_cym366_cym379.xvg" ]; then
        stats=$(grep -v "^[#@]" "mindist_cym366_cym379.xvg" | \
                awk '{sum+=$2; n++; if(NR==1||$2<min) min=$2}
                     END {printf "avg=%.3f nm  min=%.3f nm", sum/n, min}')
        echo "  CYM366-CYM379: $stats"
        min_d=$(grep -v "^[#@]" "mindist_cym366_cym379.xvg" | \
                awk '{if(NR==1||$2<min) min=$2} END {printf "%.3f", min}')
        if (( $(echo "$min_d < 0.25" | bc -l) )); then
            echo "  -> DISULFIDE BOND (S-S < 2.5 A)"
        else
            echo "  -> NO disulfide (S-S > 2.5 A)"
        fi
    fi
else
    echo "  CYM groups not found, skipping"
fi

# ============================================================================
# Step 7: Summary
# ============================================================================
echo ""
echo "--- Summary ---"

SUMMARY="summary.txt"
cat > "$SUMMARY" << SUMEOF
Water Network Analysis Summary
$(date)
==============================

DT: ${DT} ps
Water cutoff: ${WATER_CUTOFF} nm ($(echo "$WATER_CUTOFF * 10" | bc) A)

GPS ATOM WATER COORDINATION
----------------------------
SUMEOF

for ref_name in "Leu_O" "Leu_N" "Thr_OG1" "His_ND1"; do
    if [ -f "ncontacts_water_${ref_name}.xvg" ]; then
        stats=$(grep -v "^[#@]" "ncontacts_water_${ref_name}.xvg" | \
                awk '{sum+=$2; n++} END {if(n>0) printf "%.2f", sum/n; else print "N/A"}')
        echo "  ${ref_name}: avg ${stats} waters within ${WATER_CUTOFF} nm" | tee -a "$SUMMARY"
    fi
done

echo "" >> "$SUMMARY"
echo "RDF COORDINATION NUMBERS at ${WATER_CUTOFF} nm:" >> "$SUMMARY"
for f in cn_*.xvg; do
    [ -f "$f" ] || continue
    ref=$(basename "$f" .xvg | sed 's/cn_//')
    cn=$(grep -v "^[#@]" "$f" | awk -v r="$WATER_CUTOFF" '{if($1 >= r){print $2; exit}}')
    [ -n "$cn" ] && echo "  ${ref}: cn = ${cn}" | tee -a "$SUMMARY"
done

echo "" >> "$SUMMARY"
printf "%-15s %15s %15s\n" "Candidate" "MinDist(nm)" "Bridge%" >> "$SUMMARY"
printf "%s\n" "---------------------------------------------" >> "$SUMMARY"

for cand in "${CANDIDATES[@]}"; do
    resname=$(echo "$cand" | cut -d: -f1)
    resnr=$(echo "$cand" | cut -d: -f2)
    safename="${resname}${resnr}"

    md="—"
    if [ -f "mindist_${safename}_gps.xvg" ]; then
        md=$(grep -v "^[#@]" "mindist_${safename}_gps.xvg" | \
             awk '{sum+=$2; n++} END {if(n>0) printf "%.3f", sum/n; else print "—"}')
    fi

    br="—"
    if [ -f "bridge_count_${safename}.xvg" ]; then
        br=$(grep -v "^[#@]" "bridge_count_${safename}.xvg" | \
             awk '{n++; if($2>0) nocc++} END {if(n>0) printf "%.1f%%", nocc*100.0/n; else print "—"}')
    fi

    printf "%-15s %15s %15s\n" "$safename" "$md" "$br" | tee -a "$SUMMARY"
done

if [ -f "mindist_cym366_cym379.xvg" ]; then
    echo "" >> "$SUMMARY"
    echo "DISULFIDE:" >> "$SUMMARY"
    stats=$(grep -v "^[#@]" "mindist_cym366_cym379.xvg" | \
            awk '{sum+=$2; n++; if(NR==1||$2<min) min=$2}
                 END {printf "avg=%.3f nm min=%.3f nm", sum/n, min}')
    echo "  CYM366-CYM379: $stats" | tee -a "$SUMMARY"
fi

echo ""
echo "Output: $OUT_DIR/"
echo "Done!"
