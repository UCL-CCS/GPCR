#!/bin/bash
#
# Step 06 — projection-based WF-in-DFT embedding.
# Reads the interface .npz files from 1_pyscf_interface/ and sets up, per
# geometry: a global ROKS checkpoint job, then one embedding job per active
# region. Produces spin_integrals.h5 + H_std.json + H_emb.json per region,
# consumed by 3_qdrift_input/.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"          # 3_multiscale_qsci
REPO_ROOT="$(cd "${STAGE_DIR}/.." && pwd)"
HELPERS="${STAGE_DIR}/scripts/helpers"
source "${HELPERS}/common.sh"

# Load the PySCF python environment for your site (edit as needed):
#   e.g.  source "$HOME/venvs/pyscf/bin/activate"   or   module load python
PYTHON="${PYTHON:-python3}"

EMBEDDING_PY="${HELPERS}/embedding.py"
IFACE_DIR="${STAGE_DIR}/1_pyscf_interface/interface"
OUTPUT_DIR="${SCRIPT_DIR}"

echo "============================================================"
echo "Step 06: WF-in-DFT embedding  ($STRUCT_LABEL)"
echo "============================================================"
echo "  Global XC:     $XC_GLOBAL"
echo "  Active XC:     $XC_ACTIVE"
echo "  MO source:     $MO_SOURCE"
echo "  Basis:         $BASIS"
echo "  Target qubits: $TARGET_QUBITS"
echo "  Interface in:  $IFACE_DIR"
echo ""

MISSING=false
[ ! -f "$EMBEDDING_PY" ] && echo "  MISSING: $EMBEDDING_PY" && MISSING=true
for GEOM in $GEOM_ORDER; do
    [ ! -f "$IFACE_DIR/${GEOM}.npz" ] && \
        echo "  MISSING: $GEOM.npz (run 1_pyscf_interface first)" && MISSING=true
done
[ "$MISSING" = true ] && exit 1

# ── _map_atoms.py (maps resnum:atomname / gro:INDEX to PySCF indices) ──
cat > "$OUTPUT_DIR/_map_atoms.py" << 'MAPEOF'
#!/usr/bin/env python3
"""Map atom specs to PySCF indices. Supports resnum:atomname and gro:INDEX."""
import numpy as np, sys
def parse_gro(gro_file):
    lookup = {}
    with open(gro_file) as f: lines = f.readlines()
    for i in range(2, 2 + int(lines[1].strip())):
        line = lines[i]
        lookup[f"{int(line[0:5].strip())}:{line[10:15].strip()}"] = i - 1
    return lookup
def map_atoms(npz_file, gro_file, atom_specs):
    gro_idx = np.load(npz_file, allow_pickle=True)['qm_gro_indices']
    gro_lookup = parse_gro(gro_file)
    result = []
    for spec in atom_specs:
        if spec.startswith("gro:"):
            gro_1b = int(spec[4:])
        else:
            gro_1b = gro_lookup.get(spec)
            if gro_1b is None:
                print(f"WARNING: '{spec}' not in GRO", file=sys.stderr); continue
        matches = np.where(gro_idx == gro_1b)[0]
        if len(matches) > 0: result.append(int(matches[0]))
        else: print(f"WARNING: '{spec}' (gro={gro_1b}) not in QM", file=sys.stderr)
    return result
if __name__ == "__main__":
    print(",".join(str(i) for i in map_atoms(sys.argv[1], sys.argv[2], sys.argv[3:])))
MAPEOF
chmod +x "$OUTPUT_DIR/_map_atoms.py"

# ── global ROKS checkpoint script ──
cat > "$OUTPUT_DIR/_run_global_roks.py" << 'CHKEOF'
#!/usr/bin/env python3
"""Run global ROKS and save the checkpoint reused by all regions."""
import argparse, os, sys, time, json, numpy as np
for v in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[v] = os.environ.get("SLURM_CPUS_PER_TASK", "32")
from pyscf import gto, scf, dft, qmmm

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True); p.add_argument("--chkfile", required=True)
p.add_argument("--basis", default="def2-svp"); p.add_argument("--xc", default="B3LYP")
p.add_argument("--max-cycle", type=int, default=300)
p.add_argument("--max-memory", type=int, default=16000)
args = p.parse_args()

data = np.load(args.npz, allow_pickle=True)
with open(args.npz.replace(".npz", ".json")) as f: meta = json.load(f)
mm_coords = data["mm_coords_angstrom"]; mm_charges = data["mm_charges_e"]
charge = meta["system"]["charge"]; spin = meta["system"]["spin_2s"]
atom_str = "; ".join(meta["pyscf_input"]["atom_string"])
mol = gto.Mole(atom=atom_str, basis=args.basis, charge=charge, spin=spin,
               unit="Angstrom", max_memory=args.max_memory, verbose=4).build()
mf = qmmm.mm_charge(dft.ROKS(mol).set(xc=args.xc), mm_coords, mm_charges, unit="A")
mf.chkfile = args.chkfile
mf.max_cycle = args.max_cycle
t0 = time.time()
print(f"Running global ROKS/{args.xc} ({mol.nao} AOs, {mol.nelectron} electrons)...")
mf.kernel()
print(f"Converged: {mf.converged}, E={mf.e_tot:.12f} Ha, time={time.time()-t0:.0f}s")
print(f"Checkpoint: {args.chkfile}")
CHKEOF
chmod +x "$OUTPUT_DIR/_run_global_roks.py"

# ── FUNCTION: set up one embedding job ──
setup_embedding() {
    local GEOM="$1" REGION="$2" ATOMS="$3" CORE="$4"
    local DIR="$OUTPUT_DIR/$GEOM/$REGION"
    local NPZ="$IFACE_DIR/${GEOM}.npz"
    local GRO="${GEOM_GRO[$GEOM]}"
    local CHK="$OUTPUT_DIR/$GEOM/checkpoint/global_roks.h5"
    mkdir -p "$DIR"
    local ACTIVE
    ACTIVE=$($PYTHON "$OUTPUT_DIR/_map_atoms.py" "$NPZ" "$GRO" $ATOMS 2>"$DIR/map_warnings.txt")
    local N_REQ N_MAP
    N_REQ=$(echo $ATOMS | wc -w); N_MAP=$(echo "$ACTIVE" | tr ',' '\n' | grep -c .)
    if [ "$N_MAP" -lt "$N_REQ" ]; then
        echo "    $REGION: SKIP ($N_MAP/$N_REQ atoms mapped)"
        echo "SKIPPED" > "$DIR/SKIPPED.txt"; return 0
    fi
    local CORE_IDX="NONE"
    if [ "$CORE" != "NONE" ] && [ -n "$CORE" ]; then
        CORE_IDX=$($PYTHON "$OUTPUT_DIR/_map_atoms.py" "$NPZ" "$GRO" $CORE 2>>"$DIR/map_warnings.txt")
    fi
    echo "    $REGION: $ACTIVE"
    cat > "$DIR/run.slurm" << SEOF
#!/bin/bash
#SBATCH --job-name=emb_${GEOM}_${REGION}
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=${CPUS} --mem=${MEM}
#SBATCH --output=${DIR}/slurm_%j.out
#SBATCH --error=${DIR}/slurm_%j.err
# Load the PySCF python environment for your site (edit as needed).
echo "Embedding: ${GEOM}/${REGION} (${XC_GLOBAL}/${XC_ACTIVE}, ${MO_SOURCE})"
echo "Started: \$(date), Host: \$(hostname)"
cd ${DIR}
${PYTHON} ${EMBEDDING_PY} \\
    --npz "${NPZ}" --output-dir "${DIR}" --basis "${BASIS}" \\
    --xc "${XC_GLOBAL}" --xc-active "${XC_ACTIVE}" --mo-source "${MO_SOURCE}" \\
    --max-cycle ${MAX_CYCLE} --max-memory ${MAX_MEMORY} --mu-val ${MU_VAL} \\
    --active-atoms "${ACTIVE}" --core-atoms "${CORE_IDX}" \\
    --target-qubits ${TARGET_QUBITS} --label "${GEOM}_${REGION}" \\
    --threads ${CPUS} --global-chkfile "${CHK}"
echo "Finished: \$(date)"
SEOF
    chmod +x "$DIR/run.slurm"
}

# ── Checkpoint jobs ──
echo "=== Global ROKS checkpoints ==="
for GEOM in $GEOM_ORDER; do
    CHK_DIR="$OUTPUT_DIR/$GEOM/checkpoint"; mkdir -p "$CHK_DIR"
    NPZ="$IFACE_DIR/${GEOM}.npz"
    cat > "$CHK_DIR/run_chk.slurm" << SEOF
#!/bin/bash
#SBATCH --job-name=roks_${GEOM}
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=${CPUS} --mem=${MEM}
#SBATCH --output=${CHK_DIR}/slurm_%j.out
#SBATCH --error=${CHK_DIR}/slurm_%j.err
# Load the PySCF python environment for your site (edit as needed).
echo "ROKS checkpoint: ${GEOM} (${XC_GLOBAL})"
${PYTHON} ${OUTPUT_DIR}/_run_global_roks.py \\
    --npz "${NPZ}" --chkfile "${CHK_DIR}/global_roks.h5" \\
    --basis "${BASIS}" --xc "${XC_GLOBAL}" --max-cycle ${MAX_CYCLE} --max-memory ${MAX_MEMORY}
SEOF
    chmod +x "$CHK_DIR/run_chk.slurm"
    echo "  $GEOM: checkpoint ready"
done
echo ""

# ── Embedding jobs ──
echo "=== Embedding jobs ==="
for GEOM in $GEOM_ORDER; do
    echo "  $GEOM:"
    for REGION in ${GEOM_REGIONS[$GEOM]}; do
        case $REGION in
            4atom)    setup_embedding "$GEOM" "4atom"    "$BASE_4" "$BASE_4" ;;
            5atom)    setup_embedding "$GEOM" "5atom"    "$BASE_5" "$BASE_5" ;;
            8atom)    setup_embedding "$GEOM" "8atom"    "$SET_8"  "$SET_8"  ;;
            9atom)    setup_embedding "$GEOM" "9atom"    "$SET_9"  "$SET_9"  ;;
            9atom_2p) setup_embedding "$GEOM" "9atom_2p" "$SET_9"  "NONE"    ;;
        esac
    done
done
echo ""

# ── submit_all.sh ──
cat > "$OUTPUT_DIR/submit_all.sh" << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "Submitting all jobs (checkpoints -> embeddings)..."
declare -A CHK_JOBIDS
for geom in R_restr R_free T1_restr TH_restr E_restr E_free; do
    s="$geom/checkpoint/run_chk.slurm"; c="$geom/checkpoint/global_roks.h5"
    [ -f "$s" ] || continue
    if [ -f "$c" ]; then echo "  $geom/chk: SKIP (exists)"; CHK_JOBIDS[$geom]=""
    else R=$(sbatch "$s" 2>&1); J=$(echo "$R" | grep -oP '\d+')
         CHK_JOBIDS[$geom]="$J"; echo "  $geom/chk: $R"; fi
done
echo ""
for geom in R_restr R_free T1_restr TH_restr E_restr E_free; do
    for dir in "$geom"/*/; do
        r=$(basename "$dir"); [ "$r" = "checkpoint" ] && continue
        [ -f "$dir/run.slurm" ] || continue; [ -f "$dir/SKIPPED.txt" ] && continue
        D=""; [ -n "${CHK_JOBIDS[$geom]}" ] && D="--dependency=afterok:${CHK_JOBIDS[$geom]}"
        R=$(sbatch $D "$dir/run.slurm" 2>&1); echo "  $geom/$r: $R"
    done
done
EOF
chmod +x "$OUTPUT_DIR/submit_all.sh"

# ── check_status.sh ──
cat > "$OUTPUT_DIR/check_status.sh" << 'STATUSEOF'
#!/bin/bash
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
echo "Checkpoints:"
for g in R_restr R_free T1_restr TH_restr E_restr E_free; do
    c="$g/checkpoint/global_roks.h5"
    if [ -f "$c" ]; then printf "  %-10s OK\n" "$g"
    elif ls "$g"/checkpoint/slurm_*.out 1>/dev/null 2>&1; then printf "  %-10s RUNNING\n" "$g"
    else printf "  %-10s PENDING\n" "$g"; fi
done
echo ""
printf "%-10s %-10s %-6s %-6s %-16s %-8s\n" "Geom" "Region" "Conv" "Qbits" "E_exact(Ha)" "lin_err"
echo "--------------------------------------------------------------"
for g in R_restr R_free T1_restr TH_restr E_restr E_free; do
    for dir in "$g"/*/; do
        r=$(basename "$dir"); [ "$r" = "checkpoint" ] && continue
        if [ -f "$dir/SKIPPED.txt" ]; then printf "%-10s %-10s SKIP\n" "$g" "$r"; continue; fi
        if [ -f "$dir/embedding_info.json" ]; then
            $PY -c "import json;d=json.load(open('$dir/embedding_info.json'));e=d['energies']
print(f'$g\t$r\t{d[\"global_scf_converged\"]}\t{d[\"actual_qubits\"]}\t{e[\"E_full_exact\"]:.8f}\t{e[\"linearization_error_kcal\"]:+.1f}')
" 2>/dev/null | awk -F'\t' '{printf "%-10s %-10s %-6s %-6s %-16s %-8s\n",$1,$2,$3,$4,$5,$6}'
        elif ls "$dir"/slurm_*.out 1>/dev/null 2>&1; then printf "%-10s %-10s RUNNING\n" "$g" "$r"
        else printf "%-10s %-10s PENDING\n" "$g" "$r"; fi
    done
done
STATUSEOF
chmod +x "$OUTPUT_DIR/check_status.sh"

N_EMB=$(find "$OUTPUT_DIR" -name "run.slurm" ! -path "*/checkpoint/*" 2>/dev/null | wc -l)
echo "============================================================"
echo "Setup complete: $N_EMB embedding jobs + checkpoints"
echo "  cd $OUTPUT_DIR && ./submit_all.sh"
echo "============================================================"
