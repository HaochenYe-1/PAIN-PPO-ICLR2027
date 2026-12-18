#!/bin/bash
# Retention fork -> results/retention_fork/
#   fork_points/fork_<seed>.pt|json             stage A, seeds 51000-51023
#   stage_b/B_<seed>_f<f>_<grp>_r<rho>.json      stage B: none (rho 0), pain1 (0.05), replay (1), replay2 (0.25); f in {1, 0.1, 0.02, 0}
#   continual/B_<seed>_f<f>_<grp>_r<hp>.json     EWC (lambda 400 and 0.4) and A-GEM (memory 2,048) on the none group
#   ewc_lambda_dev/                              EWC grid on the development seeds 50000-50005 and the lambda choice
#   controls/                                    EWC lambda = 0 and A-GEM without projection next to the none run (seed 51000)
# Run from the package root (the directory that contains arenas/). stage A must finish before stage B (STEP=A, then STEP=B).
#   STEP=A WORKERS=8 bash arenas/sepsis_scm/experiments/retention_fork/run.sh
#   STEP=B WORKERS=8 bash arenas/sepsis_scm/experiments/retention_fork/run.sh
#   STEP=DEV DEV_FORK_DIR=<dir with fork_5000[0-5].pt> WORKERS=8 bash arenas/sepsis_scm/experiments/retention_fork/run.sh
#   STEP=CONTROLS FORK_DIR=<dir with fork_51000.pt> WORKERS=3 bash arenas/sepsis_scm/experiments/retention_fork/run.sh
# The development fork points (STEP=DEV) are built by stage A of this file with seeds 50000-50005 (STEP=A SEEDS_A="50000 ... 50005",
# OUT=<other dir>).
# The archived files were produced with torch 2.7.1 / numpy 1.24.4 (Linux x86_64, single-threaded CPU);
# bit-for-bit reproduction needs the same versions.
PY=${PYTHON:-python3}
set -e
WORKERS=${WORKERS:-8}
OUT=${OUT:-runs/sepsis_scm/retention_fork}
STEP=${STEP:-A}
SEEDS_A=${SEEDS_A:-$(seq 51000 51023)}
TASKS=$(mktemp)
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
run() { "$PY" -m arenas.sepsis_scm.experiments.retention_fork.run "$@"; }
case "$STEP" in
A)
  for s in $SEEDS_A; do echo "forkA:$s" >> "$TASKS"; done
  run --tasks @"$TASKS" --workers "$WORKERS" --out "$OUT" ;;
B)
  for s in $(seq 51000 51023); do for f in 1.0 0.1 0.02 0.0; do
    echo "forkB:$s:$f:none:0.0" >> "$TASKS"; echo "forkB:$s:$f:pain1:0.05" >> "$TASKS"
    echo "forkB:$s:$f:replay:1.0" >> "$TASKS"; echo "forkB:$s:$f:replay2:0.25" >> "$TASKS"
    echo "forkcl:$s:$f:ewc:400.0" >> "$TASKS"; echo "forkcl:$s:$f:ewc:0.4" >> "$TASKS"; echo "forkcl:$s:$f:agem:2048" >> "$TASKS"
  done; done
  run --tasks @"$TASKS" --workers "$WORKERS" --out "$OUT" ;;
DEV)
  for s in $(seq 50000 50005); do for f in 1.0 0.1 0.02 0.0; do for l in 0.4 4.0 40.0 400.0 4000.0 40000.0; do
    echo "forkcl:$s:$f:ewc:$l" >> "$TASKS"; done; done; done
  run --tasks @"$TASKS" --workers "$WORKERS" --out "$OUT" --fork-dir "$DEV_FORK_DIR" --cl-dir ewc_lambda_dev
  "$PY" -m arenas.sepsis_scm.experiments.retention_fork.choose_lambda "$OUT/ewc_lambda_dev" 0.4,4,40,400,4000,40000 ;;
CONTROLS)
  CTL=$(mktemp -d)
  for f in 0.1 0.0; do
    echo "forkB:51000:$f:none:0.0" >> "$TASKS"; echo "forkcl:51000:$f:ewc:0.0" >> "$TASKS"; echo "forkcl:51000:$f:agem_noproj:2048" >> "$TASKS"
  done
  run --tasks @"$TASKS" --workers "$WORKERS" --out "$CTL" --fork-dir "$FORK_DIR" --cl-dir controls
  mkdir -p "$OUT/controls"; cp "$CTL"/controls/B_*.json "$CTL"/stage_b/B_*.json "$OUT/controls/"; rm -rf "$CTL" ;;
esac
rm -f "$TASKS"
