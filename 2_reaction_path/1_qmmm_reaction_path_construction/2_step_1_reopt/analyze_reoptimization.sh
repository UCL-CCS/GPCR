#!/bin/bash
#===============================================================================
# 2_step_1_reopt_analysis.sh
#
# Analyzes the three reoptimized geometries (R, TS, T1) from v10b.
# Extracts QM/MM energy decomposition and key distances.
#
# Energy terms from gmx energy (sorted by term number):
#   $2 = COM-Pull-En. (12)   — umbrella bias
#   $3 = Quantum-En.  (13)   — QM energy
#   $4 = Potential     (14)   — total (includes bias)
#   Unbiased = Potential - COM-Pull-En.
#   MM = Unbiased - Quantum-En.
#===============================================================================

set -e

# Load GROMACS (with CP2K QM/MM) for your site (edit as needed):
#   e.g.  spack load gromacs@2026.0   or   module load gromacs

PYTHON="${PYTHON:-python3}"
GMX="gmx_mpi_d"

# --- Repo locations, resolved from this script's own path ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REACTION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"        # 2_reaction_path
REPO_ROOT="$(cd "${REACTION_DIR}/.." && pwd)"            # repo root
HELPERS="${REACTION_DIR}/scripts/helpers"
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"
RUNS_DIR="${REACTION_DIR}"
REOPT_DIR="${REACTION_DIR}/1_qmmm_reaction_path_construction/2_step_1_reopt"
OUTPUT_DIR="$REOPT_DIR/analysis"

echo "============================================================"
echo "v10b Reoptimization Analysis"
echo "============================================================"
echo "  Source: $REOPT_DIR"
echo "  Output: $OUTPUT_DIR"
echo ""

mkdir -p "$OUTPUT_DIR"

# ============================================================================
# Extract energies for each geometry
# ============================================================================

CSV="$OUTPUT_DIR/reopt_energies.csv"
echo "label,potential_kJ,quantum_kJ,pull_kJ,unbiased_kJ,mm_kJ" > "$CSV"

TMP_XVG=$(mktemp /tmp/energy_XXXXXX.xvg)

for label in R_restr T1_restr; do
    dir="$REOPT_DIR/$label"
    edr=$(ls "$dir"/reopt.edr "$dir"/pes.edr 2>/dev/null | head -1)

    if [ -z "$edr" ]; then
        echo "  $label: NO EDR"
        continue
    fi

    cd "$dir"
    if echo "14 13 12 0" | $GMX energy -f "$(basename $edr)" -o "$TMP_XVG" 2>/dev/null; then
        LAST=$(grep -v "^[#@]" "$TMP_XVG" | tail -1)
        PULL=$(echo "$LAST" | awk '{print $2}')
        QM=$(echo "$LAST" | awk '{print $3}')
        POT=$(echo "$LAST" | awk '{print $4}')
        echo "$label,$POT,$QM,$PULL" >> "$CSV"
        printf "  %-10s  Pot=%14.2f  QM=%14.2f  Pull=%10.2f\n" "$label" "$POT" "$QM" "$PULL"
    else
        echo "  $label: gmx energy FAILED"
    fi
    cd - > /dev/null
done

rm -f "$TMP_XVG"
echo ""

# ============================================================================
# Python: compute decomposition, distances, plots
# ============================================================================

$PYTHON << PYEOF
import csv, os
import numpy as np

output_dir = "$OUTPUT_DIR"
reopt_dir = "$REOPT_DIR"
csv_file = "$CSV"

ATOMS = {
    "His381_ND1": 5999, "Thr383_HG1": 6035, "Thr383_OG1": 6034,
    "Leu382_C": 6026, "Thr383_N": 6028, "Leu382_O": 6027,
    "Water11640_H1": 168157, "Water11640_O": 168156,
    "Water26204_H2": 211850, "Water26204_O": 211848,
}

def read_gro_pos(gro, idx):
    with open(gro) as f: lines = f.readlines()
    l = lines[idx + 1]
    return np.array([float(l[20:28])*10, float(l[28:36])*10, float(l[36:44])*10])

def dist(gro, n1, n2):
    try: return np.linalg.norm(read_gro_pos(gro, ATOMS[n1]) - read_gro_pos(gro, ATOMS[n2]))
    except: return None

# Read energies
data = []
with open(csv_file) as f:
    for row in csv.DictReader(f):
        label = row["label"]
        pot = float(row["potential_kJ"])
        qm = float(row["quantum_kJ"])
        pull = float(row["pull_kJ"])
        unbiased = pot - pull
        mm = unbiased - qm

        gro = os.path.join(reopt_dir, label, "reopt.gro")
        dists = {}
        if os.path.exists(gro):
            dists["ND1_HG1"] = dist(gro, "His381_ND1", "Thr383_HG1")
            dists["C_OG1"] = dist(gro, "Leu382_C", "Thr383_OG1")
            dists["WH_N"] = dist(gro, "Water11640_H1", "Thr383_N")
            dists["WO_BH2"] = dist(gro, "Water11640_O", "Water26204_H2")

        data.append({"label": label.replace("_restr",""), "pot": pot, "qm": qm,
                      "pull": pull, "unbiased": unbiased, "mm": mm, **dists})

if not data:
    print("No data!"); exit(1)

kJ2kcal = 1.0 / 4.184

# Reference = R
ref = [d for d in data if d["label"] == "R"][0]

print("=" * 90)
print("v10b Reoptimization: Energy Decomposition")
print(f"Reference: R, E_unbiased = {ref['unbiased']:.2f} kJ/mol")
print("=" * 90)
print(f"{'Label':>5s}  {'dTotal':>10s}  {'dQM':>10s}  {'dMM':>10s}  {'Pull':>8s}  {'ND1-H':>6s}  {'C-OG1':>6s}  {'WH-N':>6s}")
print(f"{'':>5s}  {'(kcal)':>10s}  {'(kcal)':>10s}  {'(kcal)':>10s}  {'(kJ)':>8s}  {'(Å)':>6s}  {'(Å)':>6s}  {'(Å)':>6s}")
print("-" * 90)

for d in data:
    dU = (d["unbiased"] - ref["unbiased"]) * kJ2kcal
    dQ = (d["qm"] - ref["qm"]) * kJ2kcal
    dM = (d["mm"] - ref["mm"]) * kJ2kcal
    nd = f"{d['ND1_HG1']:.2f}" if d.get("ND1_HG1") else "N/A"
    co = f"{d['C_OG1']:.2f}" if d.get("C_OG1") else "N/A"
    wn = f"{d['WH_N']:.2f}" if d.get("WH_N") else "N/A"
    print(f"{d['label']:>5s}  {dU:>+10.2f}  {dQ:>+10.2f}  {dM:>+10.2f}  {d['pull']:>8.1f}  {nd:>6s}  {co:>6s}  {wn:>6s}")

# Paper reference energies (kcal/mol relative to R)
print()
print("Paper reference (B3-LYP/def2-TZVP, E⁻ system):")
print("  T1: +27.2 kcal/mol")

# ============================================================================
# Plots
# ============================================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [d["label"] for d in data]
    dU = [(d["unbiased"] - ref["unbiased"]) * kJ2kcal for d in data]
    dQ = [(d["qm"] - ref["qm"]) * kJ2kcal for d in data]
    dM = [(d["mm"] - ref["mm"]) * kJ2kcal for d in data]
    dPull = [(d["pull"] - ref["pull"]) * kJ2kcal for d in data]
    dPot = [(d["pot"] - ref["pot"]) * kJ2kcal for d in data]

    x = np.arange(len(labels))
    w = 0.15

    # ---- Bar chart: energy decomposition ----
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.bar(x - 2*w, dU, w, color='#e74c3c', label='Total (unbiased)')
    ax.bar(x - w, dQ, w, color='#3498db', label='QM')
    ax.bar(x, dM, w, color='#2ecc71', label='MM')
    ax.bar(x + w, dPull, w, color='#e67e22', label='Pull bias')
    ax.bar(x + 2*w, dPot, w, color='#95a5a6', label='Biased total')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('ΔE (kcal/mol)', fontsize=13)
    ax.set_title('v10b Reoptimization: Energy Decomposition\n(relative to R)', fontsize=14)
    ax.legend(fontsize=9)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/reopt_energy_decomposition.png", dpi=200)
    plt.savefig(f"{output_dir}/reopt_energy_decomposition.pdf")
    print(f"\nPlot: {output_dir}/reopt_energy_decomposition.png")

    # ---- Distance comparison ----
    fig, ax = plt.subplots(figsize=(8, 5))

    dist_keys = [("ND1_HG1", "ND1-HG1 (N-H)"), ("C_OG1", "C-OG1 (C-O)"), ("WH_N", "WH→N")]
    colors = ['#3498db', '#2ecc71', '#e74c3c']

    for i, (key, label) in enumerate(dist_keys):
        vals = [d.get(key, 0) for d in data]
        ax.bar(x + (i-1)*w, vals, w, color=colors[i], label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Distance (Å)', fontsize=13)
    ax.set_title('Key Distances: R → TS → T1', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/reopt_distances.png", dpi=200)
    print(f"Plot: {output_dir}/reopt_distances.png")

except ImportError:
    print("matplotlib not available")

from datetime import datetime
with open(f"{output_dir}/reopt_summary.txt", "w") as f:
    f.write(f"v10b Reoptimization Analysis\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
    for d in data:
        dU = (d["unbiased"] - ref["unbiased"]) * kJ2kcal
        f.write(f"{d['label']:>5s}: dE = {dU:+.2f} kcal/mol\n")
print(f"Summary: {output_dir}/reopt_summary.txt")
print("\nDone!")
PYEOF

echo ""
echo "============================================================"
echo "  Outputs in: $OUTPUT_DIR"
echo "============================================================"
