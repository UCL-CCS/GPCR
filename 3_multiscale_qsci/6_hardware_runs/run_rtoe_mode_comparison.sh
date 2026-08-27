#!/usr/bin/env bash
# Runs all four RtoE variants (R_free, T1_restr, TH_restr, E_free) at the
# same smoke-test config already validated on R_free/raw, once per
# error-reduction mode -- to pick which mode is worth scaling to full
# production, before spending real hardware time on all four at 1M shots
# each (see run_gpcr_production.sh's shots/batching for what "full
# production scale" looked like for the GPCR system this mirrors).
#
# Loop order is mode-outer, variant-inner deliberately: once one mode's
# four variants finish, that's a complete set ready to plot together via
# plot_rtoe_energetics.py --mode <mode> -- rather than ending up with a
# partial set for every mode until the very end.
#
# rem/twirl_rem (full joint REM) are deliberately excluded -- already
# established (see relay_server.py's docstring) that joint REM doesn't
# scale to this qubit count; only the occupation-based variants are tried.
#
# Meant to run under nohup so it survives an SSH disconnect:
#   cd ~/gpcr/beast_deploy_2
#   nohup ./run_rtoe_mode_comparison.sh > logs/rtoe_mode_comparison.out 2>&1 &
#   disown
#
# Resumable, same pattern as run_gpcr_production.sh: skips any
# (variant, mode) combination that already has a saved result file, so
# re-running after an interruption picks up where it left off.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs results_rtoe

source ~/software/miniconda3/etc/profile.d/conda.sh
conda activate gpcr2

python -c "import cudaq, qiskit, iqm.qiskit_iqm, qscilib" || {
  echo "!!! Environment check failed (conda env 'gpcr2' not active or missing packages) -- aborting before running anything." >&2
  exit 1
}

VARIANTS=(R_free T1_restr TH_restr E_free)
MODES=(raw twirl rem_occ twirl_rem_occ)

# Same config validated on R_free/raw's first successful run -- smoke-test
# scale, deliberately not the eventual full-production shots/instances,
# since the point here is picking a mode cheaply, not the final answer.
SHOTS=64
MAXITER=2
N_CIRCUIT_INSTANCES=2

for mode in "${MODES[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    # Anchored on a digit right after mode (timestamp start) so mode="twirl"
    # can't glob-match "twirl_rem_occ"'s result files -- underscore isn't a
    # shell glob word boundary, so the old "_*.json" pattern silently treated
    # a completed twirl_rem_occ run as proof twirl itself was also done.
    if compgen -G "results_rtoe/rtoe_${variant}_${mode}_[0-9]*.json" > /dev/null; then
      echo "=== variant=$variant mode=$mode already completed, skipping ($(date)) ==="
      continue
    fi
    echo "=== variant=$variant mode=$mode $(date) ==="
    python -u run_rtoe_relay_beast.py \
      --variant "$variant" --mode "$mode" \
      --shots "$SHOTS" --maxiter "$MAXITER" --n-circuit-instances "$N_CIRCUIT_INSTANCES" \
      --label rtoe \
      2>&1 | tee -a "logs/rtoe_${variant}_${mode}.log" \
      || echo "!!! FAILED: variant=$variant mode=$mode -- continuing to next combination"
  done
  echo "=== mode=$mode complete for all variants -- ready to plot: python plot_rtoe_energetics.py --mode $mode ==="
done

echo "=== all combinations attempted: $(date) ==="
