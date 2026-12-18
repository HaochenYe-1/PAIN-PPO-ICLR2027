#!/bin/bash
# Admitted corrections against the exact conditional gain: 24 seeds (51000-51023).
# Needs the retention fork points (results/retention_fork/fork_points, fork_<seed>.pt and fork_<seed>.json).
# Writes $OUT/exact_<seed>.json and $OUT/nmax/nmax_<seed>.json (OUT defaults to runs/sepsis_scm/independent_q; the
# shipped copies are in results/independent_q/); the formation stage also writes formation_<seed>.json and
# warm_<seed>.npz there (intermediate inputs of the exact, nmax, gate_equivalence and theorem_check steps; about
# 35 MB, not part of the shipped results).
# Run from the package root (the directory that contains arenas/):
#   WORKERS=24 bash arenas/sepsis_scm/experiments/independent_q/run.sh
# Starts from the stored retention-fork points, produced with torch 2.7.1 / numpy 1.24.4 (Linux x86_64,
# single-threaded CPU). The formation step re-creates each fork memory and records whether it equals the stored one;
# with other versions or on another platform it does not, and the next step stops with an assertion error.
PY=${PYTHON:-python3}
set -e
WORKERS=${WORKERS:-24}
SEEDS=${SEEDS:-51000-51023}
FORK=${FORK:-arenas/sepsis_scm/results/retention_fork/fork_points}
OUT=${OUT:-runs/sepsis_scm/independent_q}
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 1. warm start (400 updates) and memory formation with call recorders; checks the memory stored at the fork
"$PY" -m arenas.sepsis_scm.experiments.independent_q.run formation --seeds "$SEEDS" --workers "$WORKERS" \
    --fork-dir "$FORK" --out "$OUT"
# 2. exact dynamic programming for stored corrections, tested directions and single-realization corrections
"$PY" -m arenas.sepsis_scm.experiments.independent_q.run exact --seeds "$SEEDS" --workers "$WORKERS" --out "$OUT"
# 3. admission re-run with the evidence cap n_max in {40, 100, 300, 1500}
"$PY" -m arenas.sepsis_scm.experiments.independent_q.evidence_cap --seeds "$SEEDS" --workers "$WORKERS" \
    --out "$OUT" --fork-dir "$FORK"
# optional: dynamic program against Monte Carlo on a synthetic policy (no stored result needed)
#   python3 -m arenas.sepsis_scm.experiments.independent_q.test_exact_gain
