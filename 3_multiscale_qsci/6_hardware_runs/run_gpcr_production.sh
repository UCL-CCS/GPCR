#!/usr/bin/env bash
# Runs all variant x mode combinations for GPCR production, sequentially --
# they share relay_server.py's fixed RELAY_PORT, so cannot run concurrently.
#
# Meant to run under nohup so it survives an SSH disconnect (tmux/screen
# aren't available here):
#
#   cd ~/gpcr/beast_deploy_2
#   nohup ./run_gpcr_production.sh > logs/gpcr_production.out 2>&1 &
#   disown
#
# Check progress any time without needing the original session:
#   tail -f logs/gpcr_production.out
#   tail -f logs/gpcr_production_<variant>_<mode>.log
#
# A single combination failing does not stop the rest -- see the `||` below
# -- so one bad run doesn't cost the other eleven. Independent of whether
# this script itself survives to the end, relay_server.py checkpoints every
# batch's job ID and raw counts to results/ as they complete, so a mid-run
# failure only risks whatever batch was actually in flight.
#
# Resumable: before running a combination, checks whether a final result
# file for it already exists in results/ and skips it if so. This means
# re-running this same script after ANY interruption (a clean per-combination
# failure, a hung connection someone had to kill -9, the whole nohup'd
# process dying) is always safe -- it picks back up wherever it left off
# instead of re-spending 1M real-hardware shots on combinations that already
# finished.
set -uo pipefail  # pipefail is required: without it, `cmd | tee file`'s
                   # exit status would always be tee's (~always 0), and the
                   # `|| echo FAILED` below would never actually trigger.

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs results

# Self-activates the conda env rather than relying on it already being
# active in whatever shell launches this script -- confirmed to matter: an
# earlier run sat doing nothing for the whole "hardware runs has not started
# yet" stretch because nohup was launched from a shell where `conda activate
# gpcr2` had been forgotten, silently running against the wrong (base)
# Python with none of cudaq/qiskit-iqm/qscilib installed.
source ~/software/miniconda3/etc/profile.d/conda.sh
conda activate gpcr2

# Fail fast and loudly if the environment still isn't right, rather than
# discovering it 12 combinations and hours later -- python -c import errors
# would otherwise just look like every combination mysteriously "FAILED".
python -c "import cudaq, qiskit, iqm.qiskit_iqm, qscilib" || {
  echo "!!! Environment check failed (conda env 'gpcr2' not active or missing packages) -- aborting before running anything." >&2
  exit 1
}

VARIANTS=(R TS P)
MODES=(raw twirl rem_occ twirl_rem_occ)

for variant in "${VARIANTS[@]}"; do
  for mode in "${MODES[@]}"; do
    if compgen -G "results/gpcr_production_${variant}_${mode}_*.json" > /dev/null; then
      echo "=== variant=$variant mode=$mode already completed, skipping ($(date)) ==="
      continue
    fi
    echo "=== variant=$variant mode=$mode $(date) ==="
    python -u run_gpcr_relay_beast.py \
      --variant "$variant" --mode "$mode" \
      --shots 1000000 --max-shots-per-batch 100000 \
      --n-circuit-instances 6 --maxiter 5 \
      --label gpcr_production \
      2>&1 | tee -a "logs/gpcr_production_${variant}_${mode}.log" \
      || echo "!!! FAILED: variant=$variant mode=$mode -- continuing to next combination"
  done
done

echo "=== all combinations attempted: $(date) ==="
