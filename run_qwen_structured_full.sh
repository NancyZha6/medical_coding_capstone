#!/usr/bin/env bash
set -u
set -o pipefail
umask 077
cd /scratch/yz705/projects/CLH_reproduction || exit 1
RUN_DIR=$(mktemp -d /scratch/yz705/qwen_structured_full_XXXXXXXX) || exit 1
export RUN_DIR
printf 'Run logs: %s\n' "$RUN_DIR"
curl -fsS --max-time 10 http://127.0.0.1:6538/v1/models > "$RUN_DIR/models.json" || exit 1
curl -fsS --max-time 10 http://127.0.0.1:6538/metrics > "$RUN_DIR/before.prom" || exit 1
date -Is > "$RUN_DIR/start_time.txt"
uv run python experiments/benchmark_qwen_structured_full.py \
  --experiment-name "mdace-qwen-structured-$(basename "$RUN_DIR")" \
  2>&1 | tee "$RUN_DIR/console.log"
RUN_EXIT=${PIPESTATUS[0]}
printf '%s\n' "$RUN_EXIT" > "$RUN_DIR/exit_code.txt"
date -Is > "$RUN_DIR/end_time.txt"
curl -fsS --max-time 10 http://127.0.0.1:6538/metrics > "$RUN_DIR/after.prom" || true
printf '\nFull-run exit code: %s\nRun logs: %s\n' "$RUN_EXIT" "$RUN_DIR"
exit "$RUN_EXIT"
