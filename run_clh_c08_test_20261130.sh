#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /scratch/yz705/projects/CLH_reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
POINTER=/scratch/yz705/clh_c08_test_latest_path.txt
if [[ -e "$POINTER" ]]; then
  printf 'STOP: a test study already exists. Inspect it before resuming: '
  cat "$POINTER"
  exit 1
fi
OUT=$(mktemp -d /scratch/yz705/clh_c08_test_XXXXXXXX)
printf '%s\n' "$OUT" > "$POINTER"
.venv/bin/python run_clh_c08_test_20261130.py prepare --output-dir "$OUT"
.venv/bin/python run_clh_c08_test_20261130.py preflight --output-dir "$OUT"
NAME=c08_test_$(basename "$OUT" | tail -c 9)
tmux new-window -d -t clh_benchmark -n "$NAME" \
  "cd /scratch/yz705/projects/CLH_reproduction && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u run_clh_c08_test_20261130.py execute --output-dir '$OUT' > '$OUT/console.log' 2>&1"
printf 'Test worker: %s\nResults: %s\n' "$NAME" "$OUT"
