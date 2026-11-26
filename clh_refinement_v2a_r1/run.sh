#!/usr/bin/env bash
set -euo pipefail
umask 077
if [ "$#" -lt 2 ]; then
  printf 'Usage: bash clh_refinement_v2a_r1/run.sh offline|preflight|run|retry|evaluate OUTPUT_DIR [options]\n' >&2
  exit 2
fi
ACTION="$1"
CANDIDATE_A_OUT="$2"
shift 2
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
REFINEMENT_PYTHON="${REFINEMENT_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
test -x "$REFINEMENT_PYTHON"
mkdir -p "$CANDIDATE_A_OUT"
CANDIDATE_A_OUT="$(cd "$CANDIDATE_A_OUT" && pwd)"
if [ "$ACTION" = evaluate ]; then
  exec "$REFINEMENT_PYTHON" -m clh_refinement_v2a_r1.evaluate --run-dir "$CANDIDATE_A_OUT" \
    --clh-project-root "$PROJECT_ROOT" "$@"
fi
PREDICTIONS="${PREDICTIONS:-/PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json}"
NOTES="${NOTES:-/scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet}"
MANIFEST="${MANIFEST:-/scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv}"
EXTRA=()
case "$ACTION" in
  offline) EXTRA=(--dry-run) ;;
  preflight) EXTRA=(--preflight-only) ;;
  run) ;;
  retry) EXTRA=(--retry-failed) ;;
  *) printf 'Unknown action: %s\n' "$ACTION" >&2; exit 2 ;;
esac
for INPUT in "$PREDICTIONS" "$NOTES" "$MANIFEST"; do test -f "$INPUT"; done
"$REFINEMENT_PYTHON" -m clh_refinement_v2a_r1.run \
  --predictions "$PREDICTIONS" --notes "$NOTES" --manifest "$MANIFEST" \
  --output-dir "$CANDIDATE_A_OUT" "${EXTRA[@]}" "$@" \
  2>&1 | tee "$CANDIDATE_A_OUT/console_${ACTION}_$(date +%Y%m%d_%H%M%S)_$$.log"
