#!/usr/bin/env bash
set -uo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
STUDY=${1:?Validation study required}
BRANCH=${2:?Branch required}
"$ROOT/.venv/bin/python" -u -m clh_b_compact_20261127.study worker \
  --study-dir "$STUDY" --variant "$BRANCH" --follow 2>&1 | tee -a "$STUDY/$BRANCH/console.log"
CODE=${PIPESTATUS[0]}
printf '%s\n' "$CODE" > "$STUDY/$BRANCH/exit_code.txt"
exit "$CODE"
