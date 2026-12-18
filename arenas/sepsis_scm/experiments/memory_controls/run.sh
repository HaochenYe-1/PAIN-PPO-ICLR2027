#!/bin/bash
# Memory controls -> results/memory_controls/<tag>_<seed>.json
#   severity-only memory: tags S1_lam0.25, S1_lam0.57, S1_lam0.81 (seeds 11000-11015) and S2 (13000-13015)
#   other backbones:      tags relu256 and onehot (seeds 16000-16011)
# The PAIN-PPO arm of the S1 / S2 seeds is taken from the main results (results/main_results), not rerun here.
# Run from the package root (the directory that contains arenas/).
#   WORKERS=8 bash arenas/sepsis_scm/experiments/memory_controls/run.sh
# The archived files were produced with torch 2.8.0 / numpy 2.0.2 (macOS arm64, single-threaded CPU);
# bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
set -e
WORKERS=${WORKERS:-8}
OUT=${OUT:-runs/sepsis_scm/memory_controls}
TASKS=$(mktemp)
for t in S1_lam0.25 S1_lam0.57 S1_lam0.81; do for s in $(seq 11000 11015); do echo "$t:$s:none+severity_final" >> "$TASKS"; done; done
for s in $(seq 13000 13015); do echo "S2:$s:none+severity_final" >> "$TASKS"; done
for t in relu256 onehot; do for s in $(seq 16000 16011); do echo "$t:$s:none+pain_final" >> "$TASKS"; done; done
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
"$PY" -m arenas.sepsis_scm.experiments.memory_controls.run --tasks @"$TASKS" --workers "$WORKERS" --out "$OUT"
rm -f "$TASKS"
