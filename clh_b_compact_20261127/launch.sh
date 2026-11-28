#!/usr/bin/env bash
set -uo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
DESTINATION=${1:?Fresh workflow directory required}
mkdir -p "$DESTINATION"
EXTRA=()
if [[ -f /scratch/yz705/clh_b2_whitespace_latest_path.txt ]]; then
  EXTRA+=("$(cat /scratch/yz705/clh_b2_whitespace_latest_path.txt)")
fi
"$ROOT/.venv/bin/python" -u -m clh_b_compact_20261127.workflow \
  --root "$DESTINATION" --cost-only-runs "${EXTRA[@]}" 2>&1 | tee -a "$DESTINATION/console.log"
CODE=${PIPESTATUS[0]}
printf '%s\n' "$CODE" > "$DESTINATION/exit_code.txt"
exit "$CODE"
