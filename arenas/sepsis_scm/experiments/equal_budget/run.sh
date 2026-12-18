#!/bin/bash
# Equal-interaction backbone (sepsis, seeds 40000-40015). Produces results/equal_budget/eb.
# Needs the output directory of learned_verifier/run.sh (warm starts, exact-verifier n_cf, 1,600-update backbone).
# usage: bash arenas/sepsis_scm/experiments/equal_budget/run.sh [LV_DIR] [OUT] [WORKERS]   (run from the repository root)
# The archived files were produced with torch 2.7.1 / numpy 1.24.4 (Linux x86_64, single-threaded CPU);
# bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
set -e
LV=${1:-runs/sepsis_scm/learned_verifier}
OUT=${2:-runs/sepsis_scm/equal_budget}
WORKERS=${3:-8}
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
TASKS=$(for s in $(seq 40000 40015); do printf 'eb:%s,' $s; done); TASKS=${TASKS%,}
"$PY" -m arenas.sepsis_scm.experiments.equal_budget.run --tasks "$TASKS" --warm-dir "$LV" --ref-dir "$LV" --out "$OUT" --workers $WORKERS
"$PY" arenas/sepsis_scm/recompute/recompute_all.py --results "$(dirname "$OUT")" equal_budget   # needs OUT and LV under one root
