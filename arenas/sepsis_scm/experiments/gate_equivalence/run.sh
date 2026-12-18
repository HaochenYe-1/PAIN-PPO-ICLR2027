#!/bin/bash
# The admission gate written as an agreement degree: 24 seeds (51000-51023) -> results/gate_equivalence/gate_<seed>.json
# Needs formation_<seed>.json, warm_<seed>.npz and exact_<seed>.json from experiments/independent_q/run.sh.
# Run from the package root (the directory that contains arenas/):
#   WORKERS=4 bash arenas/sepsis_scm/experiments/gate_equivalence/run.sh
# Starts from the stored retention-fork points, produced with torch 2.7.1 / numpy 1.24.4 (Linux x86_64,
# single-threaded CPU). Like the exact step of independent_q, it asserts that the formation step re-created each
# fork memory exactly; with other versions or on another platform that step stops first, so exact_<seed>.json is missing.
PY=${PYTHON:-python3}
set -e
WORKERS=${WORKERS:-4}
SEEDS=${SEEDS:-51000-51023}
IN=${IN:-runs/sepsis_scm/independent_q}
OUT=${OUT:-runs/sepsis_scm/gate_equivalence}
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m arenas.sepsis_scm.experiments.gate_equivalence.run --seeds "$SEEDS" --workers "$WORKERS" --inputs "$IN" \
    --out "$OUT"
