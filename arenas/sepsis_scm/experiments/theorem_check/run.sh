#!/bin/bash
# Entrywise memory-loss bound on the retention fork: 24 seeds x 4 fractions -> results/theorem_check/seed_<seed>.json
# Needs results/retention_fork/fork_points (fork_<seed>.pt, fork_<seed>.json), results/retention_fork/stage_b
# (B_<seed>_f<f>_pain1_r0.05.json) and formation_<seed>.json from experiments/independent_q/run.sh.
# Run from the package root (the directory that contains arenas/):
#   WORKERS=4 bash arenas/sepsis_scm/experiments/theorem_check/run.sh
# Reads the stored retention-fork points, produced with torch 2.7.1 / numpy 1.24.4 (Linux x86_64, single-threaded
# CPU), and compares the stored fork memory with the one re-created by the formation step of independent_q. With
# other versions or on another platform the two can differ; checks.inputs.pass_ = false in seed_<seed>.json records it.
PY=${PYTHON:-python3}
set -e
WORKERS=${WORKERS:-4}
FORK=${FORK:-arenas/sepsis_scm/results/retention_fork}
IN=${IN:-runs/sepsis_scm/independent_q}
OUT=${OUT:-runs/sepsis_scm/theorem_check}
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m arenas.sepsis_scm.experiments.theorem_check.compute --fork-points "$FORK/fork_points" \
    --fork-runs "$FORK/stage_b" --formation "$IN" --out "$OUT" --workers "$WORKERS"
