#!/bin/bash
# A fitted model as the verifier (sepsis, seeds 40000-40015). Produces results/learned_verifier/{arms,exactD}.
# usage: bash arenas/sepsis_scm/experiments/learned_verifier/run.sh [OUT] [WORKERS]   (run from the repository root)
# OUT defaults to runs/sepsis_scm/learned_verifier; OUT/warm holds the warm starts (also used by equal_budget).
# The archived files were produced with torch 2.7.1 / numpy 1.24.4 (Linux x86_64, single-threaded CPU);
# bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
set -e
OUT=${1:-runs/sepsis_scm/learned_verifier}
WORKERS=${2:-8}
SEEDS=40000-40015
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
P=arenas.sepsis_scm.experiments.learned_verifier
"$PY" -m $P.warm prefix --seeds $SEEDS --workers $WORKERS --out "$OUT"           # 400-update warm start per seed
"$PY" -m $P.run --seeds $SEEDS --workers $WORKERS --out "$OUT"                   # none, exact, cov1_100000, paired_100000
"$PY" -m $P.exact_value --run "$OUT" --seeds $SEEDS --workers $WORKERS          # exact D of every admitted lesson
"$PY" arenas/sepsis_scm/recompute/recompute_all.py --results "$(dirname "$OUT")" learned_verifier
