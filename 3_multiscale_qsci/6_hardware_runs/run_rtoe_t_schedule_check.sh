#!/usr/bin/env bash
# Colleague's time-step suggestion: 5 iterations at t=0.02,0.04,0.06,0.08,0.10
# instead of the default maxiter/t_max linear ramp (which can't reach an
# independently-small first step -- see qscilib.iterative.IterativeQSCI
# .run()'s t_schedule param docstring). eps_screen and max_hamming left at
# qscilib's own defaults (1e-3, 2) per "put eps_screen back to 1e-3" and the
# earlier finding that max_hamming beyond 2 made no difference anywhere.
#
# Mode: twirl_rem_occ only -- the mode that came out best/tied-best in 3 of
# 4 variants at the higher (256-shot) shot count, the more statistically
# reliable of the two mode-comparison checks. Shots/twirl-instances at the
# ORIGINAL smoke-test scale (64 shots, 8 twirl instances -- twirl_rem_occ's
# CLI default), not the 256-shot scale, per explicit choice. All four
# variants, real hardware time.
#
# --twirl-multicircuit included since this is a twirl mode -- avoids the
# one-job-per-twirl-instance slowness found earlier in this project.
#
# Deliberately separate label (rtoe_tsched) so results stay distinguishable
# from every other sweep run so far.
#
# Resumable, same pattern as the other RtoE sweep scripts.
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
MODE=twirl_rem_occ
T_SCHEDULE="0.02,0.04,0.06,0.08,0.1"
MAXITER=5
SHOTS=64
N_CIRCUIT_INSTANCES=2
LABEL=rtoe_tsched

for variant in "${VARIANTS[@]}"; do
  if compgen -G "results_rtoe/${LABEL}_${variant}_${MODE}_[0-9]*.json" > /dev/null; then
    echo "=== variant=$variant already completed, skipping ($(date)) ==="
    continue
  fi
  echo "=== variant=$variant $(date) ==="
  python -u run_rtoe_relay_beast.py \
    --variant "$variant" --mode "$MODE" \
    --shots "$SHOTS" --maxiter "$MAXITER" --t-schedule "$T_SCHEDULE" \
    --n-circuit-instances "$N_CIRCUIT_INSTANCES" --twirl-multicircuit \
    --label "$LABEL" \
    2>&1 | tee -a "logs/${LABEL}_${variant}_${MODE}.log" \
    || echo "!!! FAILED: variant=$variant -- continuing to next variant"
done

echo "=== all t_schedule combinations attempted: $(date) ==="
