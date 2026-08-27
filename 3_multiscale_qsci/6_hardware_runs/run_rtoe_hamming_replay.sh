#!/usr/bin/env bash
# Colleague's follow-up suggestion: try loosening max_hamming (near-miss
# recovery distance) to 5 and 6, at eps_screen back to its original 1e-3
# (not 1e-4 -- explicitly asked to avoid "overwhelming" the classical
# expansion with too many proposed configs). Purely classical (see
# replay_with_eps_screen.py's docstring) -- reuses the same saved
# measurement_data_*.npz as the eps_screen=1e-4 replay, no new hardware
# time, so this runs independently of and concurrently with any hardware
# job in progress.
#
# Same temp_dir mapping as run_rtoe_eps_screen_replay.sh (recovered by
# correlating each run's calibration-snapshot timestamp against
# temp/qscilib_<timestamp>/ creation time).
#
# Resumable: skips any combination that already has a saved
# rtoe_hamming{N}_{variant}_{mode}_*.json result.
#
# Meant to run under nohup:
#   cd ~/gpcr/beast_deploy_2
#   nohup ./run_rtoe_hamming_replay.sh > logs/rtoe_hamming_replay.out 2>&1 &
#   disown
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs results_rtoe

source ~/software/miniconda3/etc/profile.d/conda.sh
conda activate gpcr2

EPS_SCREEN=1e-3
HAMMING_VALUES=(5 6)

# variant mode temp_dir -- twirl only (not raw/rem_occ/twirl_rem_occ), per
# explicit request to narrow scope rather than replay every mode
COMBOS=(
  "TH_restr twirl temp/qscilib_20260826_110051"
  "R_free twirl temp/qscilib_20260826_133538"
  "T1_restr twirl temp/qscilib_20260826_134609"
  "E_free twirl temp/qscilib_20260826_135653"
)

for max_hamming in "${HAMMING_VALUES[@]}"; do
  LABEL="rtoe_hamming${max_hamming}"
  for combo in "${COMBOS[@]}"; do
    read -r variant mode temp_dir <<< "$combo"
    if compgen -G "results_rtoe/${LABEL}_${variant}_${mode}_[0-9]*.json" > /dev/null; then
      echo "=== max_hamming=$max_hamming variant=$variant mode=$mode already replayed, skipping ($(date)) ==="
      continue
    fi
    echo "=== max_hamming=$max_hamming variant=$variant mode=$mode temp_dir=$temp_dir $(date) ==="
    python -u replay_with_eps_screen.py \
      --variant "$variant" --mode "$mode" --temp-dir "$temp_dir" \
      --eps-screen "$EPS_SCREEN" --max-hamming "$max_hamming" --label "$LABEL" \
      2>&1 | tee -a "logs/${LABEL}_${variant}_${mode}.log" \
      || echo "!!! FAILED: max_hamming=$max_hamming variant=$variant mode=$mode -- continuing"
  done
done

echo "=== all max_hamming replays attempted: $(date) ==="
