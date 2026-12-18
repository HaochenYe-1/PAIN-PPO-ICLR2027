#!/bin/bash
# Main sepsis runs: every seg file read by recompute/main_results.py.
#   S1_lam0.25 / S1_lam0.57 / S1_lam0.81 (seeds 11000-11015), S2 (13000-13015), S3 (14000-14015), S4 (21000-21011),
#   S5 (28000-28011), S6 (29000-29011), S7 (34000-34011), lam1 (18000-18011, lambda = 1),
#   budget_6000 (40000-40015), obs_proj and obs_full (41000-41015).
# The standard-budget row of the evidence-budget follow-up (seeds 40000-40015) comes from experiments/seed_blocks.
# usage: bash run.sh [workers]      (run from any directory; writes runs/sepsis_scm/main_results/seg/ under the package root,
#        or $OUT/seg/; the shipped results/ are never overwritten)
# The archived S*/lam1 files were produced with torch 2.8.0 / numpy 2.0.2, the budget_6000 / obs_* files with
# torch 2.7.1 / numpy 1.24.4; bit-for-bit reproduction needs the same versions (single-threaded CPU).
PY=${PYTHON:-python3}
W=${1:-9}
D="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$D/../../../.." && pwd)"
O="${OUT:-$ROOT/runs/sepsis_scm/main_results}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT"
L="${LOGDIR:-$ROOT/logs}/main_results"; mkdir -p "$L" "$O"
arms() {  # tag seed -> arms
  case $1 in
    S2|S3) A=none+pain_final+obs_assoc_final ;;
    S4|obs_proj) A=none+pain_final+oracle_final ;;
    *) A=none+pain_final ;;
  esac
  if { [ "$1" = S1_lam0.25 ] && [ "$2" = 11000 ]; } || { [ "$1" = S7 ] && [ "$2" = 34000 ]; }; then A=$A+pain_final_empty; fi
  echo "seg:$1:$2:$A"
}
TF="$L/tasks.txt"; : > "$TF"
for spec in "S4 21000 12" "S2 13000 16" "S3 14000 16" "S1_lam0.25 11000 16" "S1_lam0.57 11000 16" "S1_lam0.81 11000 16" \
            "S5 28000 12" "S6 29000 12" "S7 34000 12" "lam1 18000 12" \
            "budget_6000 40000 16" "obs_proj 41000 16" "obs_full 41000 16"; do
  set -- $spec
  for i in $(seq 0 $(($3 - 1))); do arms $1 $(($2 + i)) >> "$TF"; done
done
"$PY" "$D/run.py" --tasks "@$TF" --workers "$W" --out "$O" > "$L/run.log" 2>&1
# lambda calibration (seconds): avoidable share and mortality of the calibration policy along the lambda grid
"$PY" "$D/lambda_calibration.py" --out "$O/lambda_calibration.json"
