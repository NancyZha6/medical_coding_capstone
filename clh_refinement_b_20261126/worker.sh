#!/usr/bin/env bash
set -uo pipefail
umask 077
STUDY=${1:?study directory required}
BRANCH=${2:?b1 or b2 required}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
"$ROOT/.venv/bin/python" -u -m clh_refinement_b_20261126.study worker \
  --study-dir "$STUDY" --variant "$BRANCH" --follow \
  2>&1 | tee -a "$STUDY/$BRANCH/console.log"
CODE=${PIPESTATUS[0]}
printf '%s\n' "$CODE" > "$STUDY/$BRANCH/exit_code.txt"
exit "$CODE"
