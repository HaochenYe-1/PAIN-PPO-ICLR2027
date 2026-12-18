#!/bin/bash
# Distribution-shift experiment: 24 seeds (38000-38011, 39000-39011) -> results/drift/d_<seed>.json
# Run from the package root (the directory that contains arenas/). Each task is one process (spawn).
#   WORKERS=8 bash arenas/sepsis_scm/experiments/drift/run.sh
# The archived files were produced with torch 2.8.0 / numpy 2.0.2 (macOS arm64, single-threaded CPU);
# bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
set -e
WORKERS=${WORKERS:-8}
OUT=${OUT:-runs/sepsis_scm/drift}
TASKS=$(mktemp)
echo "38000:none+pain_final+pain_final_empty" >> "$TASKS"
for s in $(seq 38001 38011); do echo "$s:none+pain_final" >> "$TASKS"; done
echo "39000:none+pain_final+reh16_final+reh512_final+anchor_final+pain_final_empty" >> "$TASKS"
for s in $(seq 39001 39011); do echo "$s:none+pain_final+reh16_final+reh512_final+anchor_final" >> "$TASKS"; done
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
"$PY" -m arenas.sepsis_scm.experiments.drift.run --tasks @"$TASKS" --workers "$WORKERS" --out "$OUT"
rm -f "$TASKS"
