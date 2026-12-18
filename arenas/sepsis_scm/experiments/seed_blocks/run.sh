#!/bin/bash
# Seed blocks with the final PAIN-PPO update: every file read from results/seed_blocks/ by recompute/seed_blocks.py and
# recompute/main_results.py.
#   reference     seeds 40000-40015, rho 0.05
#   calibration   seeds 60000-60019, rho in {0.05, 0.1, 0.25, 0.5, 1}
#   confirmation  seeds 60100-60119, rho 0.05
# usage: bash run.sh [workers]      (run from any directory)
# Warm starts (.pt) are written to <block>/warm/ and are not part of the shipped results. The archived files were
# produced with torch 2.7.1 / numpy 1.24.4 (single-threaded CPU); bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
W=${1:-32}
D="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$D/../../../.." && pwd)"
O="${OUT:-$ROOT/runs/sepsis_scm/seed_blocks}"
L="${LOGDIR:-$ROOT/logs}/seed_blocks"; mkdir -p "$L"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT"
block() {  # name first_seed n_seeds rho...
  local name=$1 s0=$2 n=$3; shift 3
  local warm="" rest=""
  for i in $(seq 0 $((n - 1))); do
    s=$((s0 + i)); warm="$warm,warm:$s"; rest="$rest,backbone:$s"
    for r in "$@"; do rest="$rest,pain:$s:$r"; done
  done
  "$PY" "$D/run.py" --tasks "${warm#,}" --workers "$W" --out "$O/$name" >> "$L/$name.log" 2>&1
  "$PY" "$D/run.py" --tasks "${rest#,}" --workers "$W" --out "$O/$name" >> "$L/$name.log" 2>&1
}
block reference 40000 16 0.05
block calibration 60000 20 0.05 0.1 0.25 0.5 1
block confirmation 60100 20 0.05
