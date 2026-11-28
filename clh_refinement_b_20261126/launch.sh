#!/usr/bin/env bash
# Experiment coordinator: pilot then full development using two existing model APIs.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
SESSION=clh_benchmark
tmux has-session -t "$SESSION"
B1_URL=${B1_URL:-http://127.0.0.1:6546/v1}
B2_URL=${B2_URL:-http://127.0.0.1:6547/v1}
"$PY" - "$B1_URL" "$B2_URL" <<'PY'
import sys
import httpx
from clh_refinement_b_20261126.study import V1_DEFAULTS
for base_url in sys.argv[1:]:
    try:
        response=httpx.get(base_url.rstrip('/')+'/models',timeout=15)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SystemExit(f'STOP: model API unavailable at {base_url}. Start the model service separately.') from exc
    card=next((c for c in response.json()['data'] if c.get('id')==V1_DEFAULTS['model']),None)
    if (not card or card.get('root')!=V1_DEFAULTS['expected_model_root']
        or (card.get('max_model_len') or 0)<V1_DEFAULTS['minimum_server_context']):
        raise SystemExit(f'STOP: model or context differs at {base_url}.')
    print(f'Model API ready: {base_url}',flush=True)
PY
STUDY_ROOT=$(mktemp -d /scratch/yz705/clh_b1_b2_XXXXXXXX)
RUN_STARTED=$("$PY" -c 'import time;print(time.time())')
trap 'code=$?; "$PY" -m clh_refinement_b_20261126.costs "$STUDY_ROOT" "$RUN_STARTED" "$code" || true' EXIT
printf '%s\n' "$STUDY_ROOT" > /scratch/yz705/clh_b1_b2_latest_path.txt
printf 'Experiments: %s\n' "$STUDY_ROOT"
run_pair() {
  local label=$1
  shift
  local destination="$STUDY_ROOT/$label"
  "$PY" -m clh_refinement_b_20261126.study prepare --study-dir "$destination" \
    --b1-url "$B1_URL" --b2-url "$B2_URL" "$@"
  for branch in b1 b2; do
    tmux new-window -d -t "$SESSION" -n "${branch}-${label}" \
      "bash '$ROOT/clh_refinement_b_20261126/worker.sh' '$destination' '$branch'"
  done
  while [[ ! -f "$destination/b1/exit_code.txt" || ! -f "$destination/b2/exit_code.txt" ]]; do
    for branch in b1 b2; do
      if [[ -f "$destination/$branch/exit_code.txt" && "$(cat "$destination/$branch/exit_code.txt")" != 0 ]]; then
        printf 'STOP: %s failed. Inspect %s/%s/console.log; no new experiment launched.\n' "$branch" "$destination" "$branch"
        return 1
      fi
    done
    printf 'Waiting for %s workers; logs under %s/{b1,b2}/console.log\n' "$label" "$destination"
    sleep 30
  done
  test "$(cat "$destination/b1/exit_code.txt")" = 0
  test "$(cat "$destination/b2/exit_code.txt")" = 0
  "$PY" -m clh_refinement_b_20261126.study evaluate --study-dir "$destination"
}
run_pair pilot
run_pair development --all-notes
printf 'Both development experiments completed. Results: %s/development/evaluation\n' "$STUDY_ROOT"
