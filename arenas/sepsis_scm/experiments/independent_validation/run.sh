#!/bin/bash
# Paired against independent verification (sepsis segment S3, seeds 14000-14015).
# Produces results/independent_validation/{seg,exactD}.
# usage: bash arenas/sepsis_scm/experiments/independent_validation/run.sh [OUT] [WORKERS]   (run from the repository root)
# The archived files were produced with torch 2.8.0 / numpy 2.0.2 (macOS arm64, single-threaded CPU);
# bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
set -e
OUT=${1:-runs/sepsis_scm/independent_validation}
WORKERS=${2:-5}
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
TASKS=$(for s in $(seq 14000 14015); do printf 'seg:%s:none+pain_final+cf_indep_final,' $s; done); TASKS=${TASKS%,}
P=arenas.sepsis_scm.experiments.independent_validation
"$PY" -m $P.run --tasks "$TASKS" --workers $WORKERS --out "$OUT"
"$PY" -m $P.exact_value --run "$OUT" --seeds 14000-14015 --workers $WORKERS
"$PY" arenas/sepsis_scm/recompute/recompute_all.py --results "$(dirname "$OUT")" independent_validation
