#!/usr/bin/env bash
# Build the Guarded Maze code tree: the Return Capping code base at a fixed commit, our patches to four of its
# files, and our own files. The upstream repository has no license, so this repository ships only the patches.
# usage: ./setup_rcap.sh [TARGET_DIR]     (default: ./rcap, ignored by git)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$HERE/rcap}"
URL="https://github.com/HarryMJMead/cvar-return-capping.git"
COMMIT="29efde316948c349edb6e38310e195a46a2bd0b9"

if [ -e "$TARGET" ]; then
  echo "$TARGET already exists; remove it or pass another directory" >&2
  exit 1
fi
git clone --quiet "$URL" "$TARGET"
cd "$TARGET"
git checkout --quiet "$COMMIT"

# main_ret.py = main.py plus the fork hooks; it is created from the unpatched main.py.
cp main.py main_ret.py
git apply --whitespace=nowarn \
  "$HERE/patches/main.patch" \
  "$HERE/patches/main_ret.patch" \
  "$HERE/patches/ppo_fast_act.patch" \
  "$HERE/patches/policies_init.patch"

cp "$HERE/src/PainPPO.py" policies/PainPPO.py
cp "$HERE/src/retention_hooks.py" retention_hooks.py
cp "$HERE/src/pstar.py" pstar.py
cp "$HERE/src/config/policy/PainPPO.yaml" config/policy/PainPPO.yaml
echo "ready: $TARGET (upstream $COMMIT + patches + PainPPO)"
