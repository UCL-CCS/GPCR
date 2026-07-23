#!/bin/bash
#===============================================================================
# extract_and_analyze_geometries.sh
#
# Extract candidate reactant geometries from MD trajectory:
#   1. Key frames: first, min-NH, avg-NH, good-H-bond, last
#   2. GROMOS clustering on GPS region → cluster centroids
#   3. Analyze all candidates (key distances, water counts)
#   4. Summary table with recommendations
#
# Usage (called by per-run sbatch):
#   bash extract_and_analyze_geometries.sh \
#       --tpr topol.tpr --xtc md.xtc --nh-xvg nh_dist.xvg \
#       --output-dir geometries/ --gmx gmx
#
# NOTE: residue numbers (His 381, Leu 382, Thr 383, Phe 348, GPS 380-385) and
#       distance thresholds below are hardcoded for this system. If changed,
#       keep them consistent with water_network_analysis.sh.
#===============================================================================

set -e

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --tpr)        TPR="$2"; shift 2 ;;
        --xtc)        XTC="$2"; shift 2 ;;
        --nh-xvg)     NH_XVG="$2"; shift 2 ;;
        --output-dir) OUT_DIR="$2"; shift 2 ;;
        --gmx)        GMX="$2"; shift 2 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

GMX="${GMX:-gmx}"
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

echo ""
echo "========================================================================"
echo "GEOMETRY EXTRACTION & ANALYSIS"
echo "========================================================================"
echo ""

# ============================================================================
# FUNCTION: Measure key distances in a structure
# ============================================================================
analyze_structure() {
    local GRO="$1"
    local LABEL="$2"
    local QUIET="$3"   # set to "quiet" to suppress verbose output

    if [ ! -f "$GRO" ]; then
        [ "$QUIET" != "quiet" ] && echo "  [$LABEL] File not found: $GRO"
        return 1
    fi

    # His381:ND1 - Thr383:HG1 (proton transfer distance)
    $GMX distance -f "$GRO" -s "$GRO" \
        -select "com of (resid 381 and name ND1) plus com of (resid 383 and name HG1)" \
        -oall /tmp/_d1_$$.xvg -xvg none
    local d_NH=$(tail -1 /tmp/_d1_$$.xvg | awk '{printf "%.2f", $2*10}')

    # His381:ND1 - Thr383:OG1 (H-bond heavy atoms)
    $GMX distance -f "$GRO" -s "$GRO" \
        -select "com of (resid 381 and name ND1) plus com of (resid 383 and name OG1)" \
        -oall /tmp/_d2_$$.xvg -xvg none
    local d_NO=$(tail -1 /tmp/_d2_$$.xvg | awk '{printf "%.2f", $2*10}')

    # Thr383:OG1 - Leu382:C (nucleophilic attack distance)
    $GMX distance -f "$GRO" -s "$GRO" \
        -select "com of (resid 383 and name OG1) plus com of (resid 382 and name C)" \
        -oall /tmp/_d3_$$.xvg -xvg none
    local d_OC=$(tail -1 /tmp/_d3_$$.xvg | awk '{printf "%.2f", $2*10}')

    # F348:CZ - His381:CE1 (pi-pi stacking)
    $GMX distance -f "$GRO" -s "$GRO" \
        -select "com of (resid 348 and name CZ) plus com of (resid 381 and name CE1)" \
        -oall /tmp/_d4_$$.xvg -xvg none
    local d_pipi=$(tail -1 /tmp/_d4_$$.xvg | awk '{printf "%.2f", $2*10}')

    # Waters near oxyanion site (Leu382:O)
    $GMX select -f "$GRO" -s "$TPR" \
        -select "resname TIP3 and name OH2 and within 0.4 of (resid 382 and name O)" \
        -on /tmp/_oxywat_$$.ndx
    local n_oxywat=$(grep -v '^\[' /tmp/_oxywat_$$.ndx | wc -w)

    # Waters near GPS
    $GMX select -f "$GRO" -s "$TPR" \
        -select "resname TIP3 and name OH2 and within 0.5 of (resid 380-385)" \
        -on /tmp/_gpswat_$$.ndx
    local n_gpswat=$(grep -v '^\[' /tmp/_gpswat_$$.ndx | wc -w)

    rm -f /tmp/_d?_$$.xvg /tmp/_*wat_$$.ndx

    # Verbose output
    if [ "$QUIET" != "quiet" ]; then
        echo ""
        echo "--- $LABEL ---"
        echo "    File: $(basename $GRO)"
        printf "    His381:ND1 → Thr383:HG1:  %6s Å" "$d_NH"
        if [ -n "$d_NH" ]; then
            if [ "$(echo "$d_NH < 1.8" | bc -l)" = "1" ]; then
                echo "  ⚠ TOO CLOSE"
            elif [ "$(echo "$d_NH < 2.5" | bc -l)" = "1" ]; then
                echo "  ✓ H-bond (reactive)"
            elif [ "$(echo "$d_NH < 3.5" | bc -l)" = "1" ]; then
                echo "  ~ Weak H-bond"
            else
                echo "  ✗ No H-bond"
            fi
        else
            echo ""
        fi
        printf "    His381:ND1 → Thr383:OG1:  %6s Å\n" "$d_NO"
        printf "    Thr383:OG1 → Leu382:C:    %6s Å" "$d_OC"
        if [ -n "$d_OC" ] && [ "$(echo "$d_OC < 3.5" | bc -l)" = "1" ]; then
            echo "  ✓ Close for attack"
        else
            echo ""
        fi
        printf "    F348:CZ → His381:CE1:     %6s Å" "$d_pipi"
        if [ -n "$d_pipi" ] && [ "$(echo "$d_pipi < 5.0" | bc -l)" = "1" ]; then
            echo "  ✓ π-π intact"
        else
            echo ""
        fi
        printf "    Waters near GPS (5Å):     %6s\n" "$n_gpswat"
        printf "    Waters near Leu382:O (4Å): %5s\n" "$n_oxywat"
    fi

    # Export for summary table
    _LAST_NH="$d_NH"
    _LAST_NO="$d_NO"
    _LAST_OC="$d_OC"
    _LAST_PIPI="$d_pipi"
    _LAST_WAT="$n_gpswat"
    _LAST_OXYWAT="$n_oxywat"
}

# ============================================================================
# STEP 1: Extract candidate frames from NH distance
# ============================================================================
echo "========================================================================"
echo "STEP 1: EXTRACTING CANDIDATE FRAMES"
echo "========================================================================"

if [ ! -f "$NH_XVG" ]; then
    echo "ERROR: NH distance file not found: $NH_XVG"
    exit 1
fi

# Statistics
grep -v '^[#@]' "$NH_XVG" | awk '{d=$2*10; sum+=d; sumsq+=d*d; n++; if(d<2.8) hb++}
     END {
         avg=sum/n;
         std=sqrt(sumsq/n - avg*avg);
         occ=(hb+0)/n*100;
         printf "    Mean distance:     %.2f +/- %.2f A\n", avg, std;
         printf "    H-bond occupancy:  %.1f%% (cutoff 2.8 A)\n", occ;
         printf "    Frames analyzed:   %d\n", n
     }'

# First frame
t_first=$(grep -v '^[#@]' "$NH_XVG" | head -1 | awk '{print $1}')
echo ""
echo "  Extracting first frame (t = $t_first ps)..."
echo "0" | $GMX trjconv -f "$XTC" -s "$TPR" -dump "$t_first" \
    -o first_frame.gro

# Min NH distance
t_min=$(grep -v '^[#@]' "$NH_XVG" | awk '{if(NR==1 || $2<min){min=$2; t=$1}} END{print t}')
d_min=$(grep -v '^[#@]' "$NH_XVG" | awk '{if(NR==1 || $2<min){min=$2}} END{printf "%.2f", min*10}')
echo "  Extracting min NH distance (t = $t_min ps, d = $d_min A)..."
echo "0" | $GMX trjconv -f "$XTC" -s "$TPR" -dump "$t_min" \
    -o min_nh_distance.gro

# Avg NH distance
avg_dist=$(grep -v '^[#@]' "$NH_XVG" | awk '{sum+=$2; n++} END{print sum/n}')
t_avg=$(grep -v '^[#@]' "$NH_XVG" | awk -v avg="$avg_dist" 'BEGIN{mindiff=999} {diff=($2-avg)^2; if(diff<mindiff){mindiff=diff; t=$1}} END{print t}')
echo "  Extracting avg NH distance frame (t = $t_avg ps)..."
echo "0" | $GMX trjconv -f "$XTC" -s "$TPR" -dump "$t_avg" \
    -o avg_nh_distance.gro

# Good H-bond range (1.8-2.5 A)
t_good=$(grep -v '^[#@]' "$NH_XVG" | awk '{d=$2*10; if(d > 1.8 && d < 2.5){print $1; exit}}')
if [ -n "$t_good" ]; then
    echo "  Extracting good H-bond frame (t = $t_good ps)..."
    echo "0" | $GMX trjconv -f "$XTC" -s "$TPR" -dump "$t_good" \
        -o good_hbond.gro
else
    echo "  No frame found in 1.8-2.5 A range"
fi

# Last frame
t_last=$(grep -v '^[#@]' "$NH_XVG" | tail -1 | awk '{print $1}')
echo "  Extracting last frame (t = $t_last ps)..."
echo "0" | $GMX trjconv -f "$XTC" -s "$TPR" -dump "$t_last" \
    -o last_frame.gro

# ============================================================================
# STEP 2: GROMOS clustering on GPS region
# ============================================================================
echo ""
echo "========================================================================"
echo "STEP 2: GROMOS CLUSTERING (GPS region)"
echo "========================================================================"
echo ""

echo "  Creating GPS heavy-atom index..."
cat << EOF | $GMX make_ndx -f "$TPR" -o _gps_region.ndx
r 380-385 & ! a H*
q
EOF

GPS_GROUP=$(grep -c '^\[' _gps_region.ndx)
GPS_GROUP=$((GPS_GROUP - 1))

echo "  Running GROMOS clustering (cutoff 0.1 nm)..."
echo "$GPS_GROUP $GPS_GROUP" | $GMX cluster -f "$XTC" -s "$TPR" -n _gps_region.ndx \
    -method gromos -cutoff 0.1 \
    -cl _clusters.pdb \
    -g _cluster.log \
    -sz cluster_size.xvg \
    -clid cluster_id.xvg \
    -dt 100 \
   

if [ -f "cluster_size.xvg" ]; then
    n_clusters=$(grep -v "^[@#]" cluster_size.xvg | wc -l)
    echo "  Total clusters: $n_clusters"
    echo ""
    echo "  Top 5 clusters by population:"
    echo "    Cluster   Size"
    grep -v "^[@#]" cluster_size.xvg | sort -k2 -nr | head -5 | \
        awk '{printf "    %7d   %4d frames\n", $1, $2}'

    # Extract FULL SYSTEM structures at cluster centroid times
    echo ""
    echo "  Extracting cluster centroids (full system)..."
    cluster_num=0
    grep "^TITLE" _clusters.pdb | head -5 | while read -r line; do
        cluster_num=$((cluster_num + 1))
        time=$(echo "$line" | sed 's/.*t= *\([0-9.]*\).*/\1/')
        echo "    Cluster $cluster_num centroid at t = $time ps"
        echo "0" | $GMX trjconv -f "$XTC" -s "$TPR" -dump "$time" \
            -o "cluster_${cluster_num}.gro"
    done

    # Also find which cluster has lowest mean NH distance
    if [ -f "cluster_id.xvg" ]; then
        echo ""
        echo "  Cluster NH distance analysis:"
        # Merge cluster IDs with NH distances by time
        paste <(grep -v "^[@#]" cluster_id.xvg) <(cat "$NH_XVG") | \
            awk '{cid=$2; nh=$4*10;
                  sum[cid]+=nh; n[cid]++;
                  if(!(cid in minnh) || nh<minnh[cid]) minnh[cid]=nh}
                 END {for(c in sum) printf "    Cluster %d: mean NH = %.2f A, min NH = %.2f A, n = %d\n", c, sum[c]/n[c], minnh[c], n[c]}' | \
            sort -t= -k2 -n | head -5
    fi
else
    echo "  WARNING: Clustering failed"
fi

rm -f _gps_region.ndx _clusters.pdb _cluster.log

# ============================================================================
# STEP 3: ANALYZE ALL CANDIDATE STRUCTURES
# ============================================================================
echo ""
echo "========================================================================"
echo "STEP 3: CANDIDATE ANALYSIS"
echo "========================================================================"

for gro in first_frame.gro min_nh_distance.gro avg_nh_distance.gro \
           good_hbond.gro last_frame.gro cluster_*.gro; do
    [ -f "$gro" ] && analyze_structure "$gro" "$(basename $gro .gro)"
done

# ============================================================================
# STEP 4: SUMMARY TABLE
# ============================================================================
echo ""
echo "========================================================================"
echo "SUMMARY TABLE"
echo "========================================================================"
echo ""

SUMMARY_TSV="summary.tsv"
SUMMARY_TXT="summary.txt"

# Headers
printf "%-30s %8s %8s %8s %8s %6s %6s %s\n" \
    "Structure" "ND1-HG1" "ND1-OG1" "OG1-C" "F-H_pi" "H2O" "OxyH2O" "Recommendation" | tee "$SUMMARY_TXT"
printf "%-30s %8s %8s %8s %8s %6s %6s %s\n" \
    "------------------------------" "--------" "--------" "--------" "--------" "------" "------" "---------------" | tee -a "$SUMMARY_TXT"
echo -e "Structure\tND1-HG1\tND1-OG1\tOG1-C\tF-H_pi\tWaters\tOxyH2O\tRecommendation" > "$SUMMARY_TSV"

for gro in first_frame.gro min_nh_distance.gro avg_nh_distance.gro \
           good_hbond.gro last_frame.gro cluster_*.gro; do
    [ -f "$gro" ] || continue
    LABEL=$(basename "$gro" .gro)

    analyze_structure "$gro" "$LABEL" quiet

    # Recommendation
    recommend="?"
    if [ -n "$_LAST_NH" ]; then
        if [ "$(echo "$_LAST_NH < 1.8" | bc -l)" = "1" ]; then
            recommend="⚠ TOO CLOSE"
        elif [ "$(echo "$_LAST_NH < 2.5" | bc -l)" = "1" ]; then
            recommend="✓ GOOD"
        elif [ "$(echo "$_LAST_NH < 3.5" | bc -l)" = "1" ]; then
            recommend="~ WEAK"
        else
            recommend="✗ NO H-BOND"
        fi
    fi

    printf "%-30s %8s %8s %8s %8s %6s %6s %s\n" \
        "$LABEL" "$_LAST_NH" "$_LAST_NO" "$_LAST_OC" "$_LAST_PIPI" \
        "$_LAST_WAT" "$_LAST_OXYWAT" "$recommend" | tee -a "$SUMMARY_TXT"
    echo -e "$LABEL\t$_LAST_NH\t$_LAST_NO\t$_LAST_OC\t$_LAST_PIPI\t$_LAST_WAT\t$_LAST_OXYWAT\t$recommend" >> "$SUMMARY_TSV"
done

echo "" | tee -a "$SUMMARY_TXT"
echo "Legend:" | tee -a "$SUMMARY_TXT"
echo "  ND1-HG1 = His381:ND1 -> Thr383:HG1 (proton transfer)" | tee -a "$SUMMARY_TXT"
echo "  ND1-OG1 = His381:ND1 -> Thr383:OG1 (H-bond heavy atoms)" | tee -a "$SUMMARY_TXT"
echo "  OG1-C   = Thr383:OG1 -> Leu382:C   (nucleophilic attack)" | tee -a "$SUMMARY_TXT"
echo "  F-H_pi  = Phe348:CZ  -> His381:CE1 (pi-pi stacking)" | tee -a "$SUMMARY_TXT"
echo "  H2O     = Waters within 5A of GPS (resid 380-385)" | tee -a "$SUMMARY_TXT"
echo "  OxyH2O  = Waters within 4A of Leu382:O (oxyanion)" | tee -a "$SUMMARY_TXT"
echo "" | tee -a "$SUMMARY_TXT"
echo "Recommendation: ✓ GOOD (1.8-2.5 A) | ~ WEAK (2.5-3.5 A) | ✗ NO H-BOND (>3.5 A) | ⚠ TOO CLOSE (<1.8 A)" | tee -a "$SUMMARY_TXT"

# ============================================================================
# STEP 5: BEST CANDIDATE
# ============================================================================
echo "" | tee -a "$SUMMARY_TXT"
echo "========================================================================"
echo "RECOMMENDATION" | tee -a "$SUMMARY_TXT"
echo "========================================================================"

BEST=""
BEST_DIST=999

for gro in good_hbond.gro avg_nh_distance.gro cluster_*.gro last_frame.gro; do
    [ -f "$gro" ] || continue
    $GMX distance -f "$gro" -s "$gro" \
        -select "com of (resid 381 and name ND1) plus com of (resid 383 and name HG1)" \
        -oall /tmp/_best_$$.xvg -xvg none
    d=$(tail -1 /tmp/_best_$$.xvg | awk '{print $2*10}')
    rm -f /tmp/_best_$$.xvg

    if [ -n "$d" ]; then
        in_range=$(echo "$d > 1.8 && $d < 2.5" | bc -l)
        if [ "$in_range" -eq 1 ]; then
            diff=$(echo "($d - 2.0)^2" | bc -l)
            if [ "$(echo "$diff < $BEST_DIST" | bc -l)" = "1" ]; then
                BEST_DIST=$diff
                BEST=$(basename "$gro")
            fi
        fi
    fi
done

if [ -n "$BEST" ]; then
    echo "  ★ RECOMMENDED: $BEST" | tee -a "$SUMMARY_TXT"
else
    echo "  No ideal candidate in 1.8-2.5 A range." | tee -a "$SUMMARY_TXT"
    echo "  Consider cluster centroids or min_nh_distance.gro" | tee -a "$SUMMARY_TXT"
fi

echo ""
echo "Output files: $OUT_DIR/"
ls -1 *.gro *.txt *.tsv *.xvg | sed 's/^/  /'
echo ""
echo "Done!"
