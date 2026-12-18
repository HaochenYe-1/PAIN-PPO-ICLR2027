#!/bin/bash
# Policy-class ceiling: greedy key-wise search over deterministic 144-key policies, seeds 40000-40007
# -> results/policy_class_ceiling/ceiling_proj_<seed>.json
# usage: bash run.sh [workers]      (run from any directory)
# The archived files record no library versions.
PY=${PYTHON:-python3}
W=${1:-8}
D="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$D/../../../.." && pwd)"
O="${OUT:-$ROOT/runs/sepsis_scm/policy_class_ceiling}"; mkdir -p "$O"
L="${LOGDIR:-$ROOT/logs}/policy_class_ceiling"; mkdir -p "$L"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT" MED_OBS=proj
cd "$ROOT"
for s in $(seq 40000 40007); do
  "$PY" "$D/class_ceiling.py" --seed $s --n-in 16000 --n-out 8000 --sweeps 3 --min-gain 0.002 --workers "$W" \
    --out "$O/ceiling_proj_$s.json" > "$L/ceiling_proj_$s.log" 2>&1
done
