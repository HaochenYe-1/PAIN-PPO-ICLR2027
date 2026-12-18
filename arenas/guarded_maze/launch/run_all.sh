#!/usr/bin/env bash
# Run every line of launch/runs.txt, JOBS runs at a time (default 8). Each run uses one CPU core and takes about
# 20-25 minutes (PAIN-PPO) on a recent CPU. Output goes to $OUT (default ./runs), one subdirectory per line.
# usage: launch/run_all.sh [LINE_FILTER_REGEX]
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS=${JOBS:-8}; BASE=${OUT:-$HERE/../runs}; FILTER=${1:-.}
expand() { local IFS=,; for r in $1; do if [[ $r == *-* ]]; then seq "${r%-*}" "${r#*-}"; else echo "$r"; fi; done; }
grep -v '^#' "$HERE/runs.txt" | grep -E "$FILTER" | while read -r arm seeds dst _; do
  dir="$BASE/$(dirname "${dst#results/}")"
  for s in $(expand "$seeds"); do printf '%s\0%s\0%s\0' "$dir" "$arm" "$s"; done
done | xargs -0 -n 3 -P "$JOBS" sh -c 'OUT="$1" exec "$0" "$2" "$3"' "$HERE/train.sh"
