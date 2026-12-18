#!/usr/bin/env bash
# Train one Guarded Maze run.
# usage: launch/train.sh ARM SEED [NUM_STEPS]
#   ARM: painppo | rc | fork_off | fork_kept | fork_frozen | rc_fork
#        nmin1 .. nmin4 | no_tail | eps<value> | purity<value> | rho<value>
# Environment: RCAP (code tree from setup_rcap.sh, default ./rcap), OUT (output directory, default ./runs),
#              PYTHON (default python).
# Writes OUT/<ARM>_s<SEED>.csv (one row per update), OUT/logs/, and for PAIN-PPO arms and rc_fork OUT/snap_<ARM>_s<SEED>/
# (hooks.jsonl telemetry; fork arms and rc_fork keep the snapshots of updates 99, 149, 199; fork arms also cohort.npz, pstar.json).
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM=$1; S=$2; NS=${3:-2000000}
[ -n "$ARM" ] && [ -n "$S" ] || { sed -n '2,9p' "$0"; exit 2; }
RCAP=${RCAP:-$HERE/rcap}; OUT=${OUT:-$HERE/runs}; PYTHON=${PYTHON:-python}
RCAP=$(cd "$RCAP" && pwd); mkdir -p "$OUT/logs"; OUT=$(cd "$OUT" && pwd)
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FAST_ACT=1

# Shared configuration (Return Capping's Guarded Maze settings).
C="env=guarded_maze_cesor policy.frames_per_batch=10000 policy.epochs_per_batch=6 policy.sub_batch_size=500 policy.lr=1e-3"
C="$C num_steps=$NS cap_return=True cap_alpha=0.05 cap_tau=0.2 minimum_return_cap=-0.014453125 +env.seed=$S policy.seed=$S"
PAIN="policy=PainPPO"                                   # final configuration = config/policy/PainPPO.yaml
SNAP=$OUT/snap_${ARM}_s$S
FORK="FORK_AT=100 FORK_BACKBONE=ppo SNAP_FORK=100"      # fork at update 100 (1M steps), plain PPO afterwards
RETAIN="FORK_RHO=1.0 FORK_ETA_NEW=0.9"
IS_FORK=0
case $ARM in
  painppo)     E="SNAP_DIR=$SNAP";                               CMD="main_ret.py $C $PAIN" ;;
  rc)          E="";                                             CMD="main.py $C policy=PPO" ;;
  fork_off)    E="SNAP_DIR=$SNAP $FORK FORK_PAIN=off";           CMD="main_ret.py $C $PAIN"; IS_FORK=1 ;;
  fork_kept)   E="SNAP_DIR=$SNAP $FORK FORK_PAIN=kept $RETAIN";   CMD="main_ret.py $C $PAIN"; IS_FORK=1 ;;
  fork_frozen) E="SNAP_DIR=$SNAP $FORK FORK_PAIN=frozen $RETAIN"; CMD="main_ret.py $C $PAIN"; IS_FORK=1 ;;
  rc_fork)     E="SNAP_DIR=$SNAP $FORK";                         CMD="main_ret.py $C policy=PPO" ;;
  nmin[0-9]*)  E="SNAP_DIR=$SNAP";                               CMD="main_ret.py $C $PAIN policy.k_min=${ARM#nmin}" ;;
  no_tail)     E="SNAP_DIR=$SNAP";                               CMD="main_ret.py $C $PAIN policy.q_tail=1.0" ;;
  eps*)        E="SNAP_DIR=$SNAP";                               CMD="main_ret.py $C $PAIN policy.gain_eps=${ARM#eps}" ;;
  purity*)     E="SNAP_DIR=$SNAP";                               CMD="main_ret.py $C $PAIN policy.purity=${ARM#purity}" ;;
  rho*)        E="SNAP_DIR=$SNAP";                               CMD="main_ret.py $C $PAIN policy.rho_P=${ARM#rho}" ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
CSV=$OUT/${ARM}_s$S.csv; LOG=$OUT/logs/${ARM}_s$S.log
[ -e "$CSV" ] && { echo "exists: $CSV"; exit 3; }
HDIR=$(mktemp -d)
cd "$RCAP"
env $E RC_OUT="$CSV" "$PYTHON" -u $CMD "hydra.run.dir=$HDIR" > "$LOG" 2>&1
rm -rf "${HDIR:?}"
if [ $IS_FORK = 1 ] && [ -e "$SNAP/cohort.npz" ]; then
  "$PYTHON" pstar.py "$SNAP" > "$SNAP/pstar.json"
fi
if [ $IS_FORK = 1 ] || [ "$ARM" = rc_fork ]; then    # fork runs keep the snapshots of updates 99, 149 and 199
  for f in "$SNAP"/u*.pt; do [ -e "$f" ] || continue; case $(basename "$f") in u099.pt|u149.pt|u199.pt) ;; *) rm -f "$f" ;; esac; done
fi
echo "done: $CSV"
