#!/usr/bin/env bash
set -uo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
STUDY=${1:?Original development study required}
OUTPUT=${2:?Recovery output directory required}
mkdir -p "$OUTPUT"
"$ROOT/.venv/bin/python" -u clh_b2_recovery_20261126.py \
  --study-dir "$STUDY" --output-dir "$OUTPUT" 2>&1 | tee -a "$OUTPUT/console.log"
CODE=${PIPESTATUS[0]}
printf '%s\n' "$CODE" > "$OUTPUT/exit_code.txt"
exit "$CODE"
