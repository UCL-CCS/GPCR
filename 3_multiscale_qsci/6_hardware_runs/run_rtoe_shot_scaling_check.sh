#!/usr/bin/env bash
# Checks whether occupation-REM's benefit over twirl-alone grows at higher
# shot count than the original mode-comparison sweep (64 shots, 8 twirl
# instances) used -- see the twirl vs twirl_rem_occ discussion this
# follows: at 64 shots, shot noise (~6%/qubit) was comparable to or larger
# than REM's own correction size (~1.6% mean, up to ~5.4% observed on one
# circuit), so REM's benefit could easily have been swamped by sampling
# noise rather than genuinely absent. 256 shots (4x) and 20 twirl instances
# (vs 8) should shrink that noise floor enough to tell.
#
# Only twirl and twirl_rem_occ -- raw/rem_occ aren't part of this
# question -- across all four variants, real hardware time (NOT a
# saved-data replay like the eps_screen check).
#
# Deliberately separate label (rtoe_shotscale) from both the original
# sweep's "rtoe" and the eps_screen replay's "rtoe_eps1e-4", so all three
# stay distinguishable and reproducible without overwriting each other.
#
# Resumable, same pattern as run_rtoe_mode_comparison.sh.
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
MODES=(twirl twirl_rem_occ)

SHOTS=256
TWIRL_INSTANCES=20
MAXITER=2
N_CIRCUIT_INSTANCES=2
LABEL=rtoe_shotscale

for variant in "${VARIANTS[@]}"; do
  for mode in "${MODES[@]}"; do
    if compgen -G "results_rtoe/${LABEL}_${variant}_${mode}_[0-9]*.json" > /dev/null; then
      echo "=== variant=$variant mode=$mode already completed, skipping ($(date)) ==="
      continue
    fi
    echo "=== variant=$variant mode=$mode $(date) ==="
    # --twirl-multicircuit: batches the 20 twirl instances into fewer
    # hardware jobs (IQMBackend.run()'s native multi-circuit list support)
    # instead of one job per instance -- added after the first attempt at
    # this sweep ran without it and was far slower than expected (each of
    # the 20 twirl instances queuing as a separate hardware job).
    python -u run_rtoe_relay_beast.py \
      --variant "$variant" --mode "$mode" \
      --shots "$SHOTS" --twirl-instances "$TWIRL_INSTANCES" \
      --maxiter "$MAXITER" --n-circuit-instances "$N_CIRCUIT_INSTANCES" \
      --twirl-multicircuit \
      --label "$LABEL" \
      2>&1 | tee -a "logs/${LABEL}_${variant}_${mode}.log" \
      || echo "!!! FAILED: variant=$variant mode=$mode -- continuing to next combination"
  done
done

echo "=== all shot-scaling combinations attempted: $(date) ==="
