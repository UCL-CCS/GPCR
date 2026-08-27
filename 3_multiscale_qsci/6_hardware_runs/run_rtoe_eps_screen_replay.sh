#!/usr/bin/env bash
# Reprocesses all 16 already-completed RtoE mode-comparison combinations with
# eps_screen=1e-4 (vs the original 1e-3), reusing each run's saved
# measurement_data_*.npz (see replay_with_eps_screen.py) -- no new hardware
# time needed. temp_dir per combination recovered by correlating each run's
# calibration-snapshot/log timestamp against temp/qscilib_<timestamp>/
# creation time (verified each has the expected measurement_data_*.npz
# before trusting the mapping).
#
# Resumable: skips any combination that already has a saved
# rtoe_eps1e-4_{variant}_{mode}_*.json result.
#
# Meant to run under nohup:
#   cd ~/gpcr/beast_deploy_2
#   nohup ./run_rtoe_eps_screen_replay.sh > logs/rtoe_eps_screen_replay.out 2>&1 &
#   disown
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs results_rtoe

source ~/software/miniconda3/etc/profile.d/conda.sh
conda activate gpcr2

EPS_SCREEN=1e-4
LABEL=rtoe_eps1e-4

# variant mode temp_dir
COMBOS=(
  "R_free raw temp/qscilib_20260826_101911"
  "E_free raw temp/qscilib_20260826_103449"
  "T1_restr raw temp/qscilib_20260826_103639"
  "TH_restr raw temp/qscilib_20260826_104236"
  "R_free rem_occ temp/qscilib_20260826_112542"
  "T1_restr rem_occ temp/qscilib_20260826_112807"
  "TH_restr rem_occ temp/qscilib_20260826_113029"
  "E_free rem_occ temp/qscilib_20260826_113256"
  "R_free twirl_rem_occ temp/qscilib_20260826_113521"
  "T1_restr twirl_rem_occ temp/qscilib_20260826_114732"
  "TH_restr twirl_rem_occ temp/qscilib_20260826_120005"
  "E_free twirl_rem_occ temp/qscilib_20260826_122433"
  "TH_restr twirl temp/qscilib_20260826_110051"
  "R_free twirl temp/qscilib_20260826_133538"
  "T1_restr twirl temp/qscilib_20260826_134609"
  "E_free twirl temp/qscilib_20260826_135653"
)

for combo in "${COMBOS[@]}"; do
  read -r variant mode temp_dir <<< "$combo"
  if compgen -G "results_rtoe/${LABEL}_${variant}_${mode}_[0-9]*.json" > /dev/null; then
    echo "=== variant=$variant mode=$mode already replayed, skipping ($(date)) ==="
    continue
  fi
  echo "=== variant=$variant mode=$mode temp_dir=$temp_dir $(date) ==="
  python -u replay_with_eps_screen.py \
    --variant "$variant" --mode "$mode" --temp-dir "$temp_dir" \
    --eps-screen "$EPS_SCREEN" --label "$LABEL" \
    2>&1 | tee -a "logs/rtoe_eps1e-4_${variant}_${mode}.log" \
    || echo "!!! FAILED: variant=$variant mode=$mode -- continuing to next combination"
done

echo "=== all eps_screen=1e-4 replays attempted: $(date) ==="
