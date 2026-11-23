#!/usr/bin/env bash
# Use an existing idle tmux shell. Does not start/stop servers or allocate GPUs.
set -euo pipefail
umask 077
if [ "$#" -lt 2 ]; then
  printf 'Usage: bash clh_refinement/run.sh offline|preflight|run|retry|evaluate OUTPUT_DIR [runner options]\n' >&2
  exit 2
fi
ACTION="$1"
REFINEMENT_OUT="$2"
shift 2
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
REFINEMENT_PYTHON="${REFINEMENT_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
PREDICTIONS="${PREDICTIONS:-/PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json}"
NOTES="${NOTES:-/scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet}"
MANIFEST="${MANIFEST:-/scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv}"
test -x "$REFINEMENT_PYTHON"
test -f "$PREDICTIONS"
test -f "$MANIFEST"
mkdir -p "$REFINEMENT_OUT"
REFINEMENT_OUT="$(cd "$REFINEMENT_OUT" && pwd)"
if [ "$ACTION" = evaluate ]; then
  "$REFINEMENT_PYTHON" -m clh_refinement.evaluate \
    --run-dir "$REFINEMENT_OUT" --predictions "$PREDICTIONS" --manifest "$MANIFEST" \
    --clh-project-root "$PROJECT_ROOT" --output-dir "$REFINEMENT_OUT/evaluation" "$@"
  exit
fi
EXTRA=()
case "$ACTION" in
  offline) EXTRA=(--dry-run) ;;
  preflight) EXTRA=(--preflight-only) ;;
  run) ;;
  retry) EXTRA=(--retry-failed) ;;
  *) printf 'Unknown action: %s\n' "$ACTION" >&2; exit 2 ;;
esac
test -f "$NOTES"
printf 'Output directory: %s\n' "$REFINEMENT_OUT"
"$REFINEMENT_PYTHON" -m clh_refinement.run \
  --predictions "$PREDICTIONS" --notes "$NOTES" --manifest "$MANIFEST" \
  --output-dir "$REFINEMENT_OUT" "${EXTRA[@]}" "$@" \
  2>&1 | tee "$REFINEMENT_OUT/console_${ACTION}_$(date +%Y%m%d_%H%M%S)_$$.log"
