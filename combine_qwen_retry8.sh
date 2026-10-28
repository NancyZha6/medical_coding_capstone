#!/usr/bin/env bash
set -euo pipefail

ROOT=${CLH_ROOT:-/scratch/yz705/projects/CLH_reproduction}
BASE=${QWEN_BASE:-"$ROOT/baseline_results/qwen38_27b_parallel_v1"}
RETRY8=${QWEN_RETRY8:-"$BASE/failed8_recovery_32k_20261019_223001"}
UPDATED=${QWEN_UPDATED_DIR:-"$BASE/merged_with_8_retries_$(date +%Y%m%d_%H%M%S)"}
PY=${CLH_PYTHON:-"$ROOT/.venv/bin/python"}
MODEL_PATH=${QWEN_MODEL_PATH:-/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B}

if [[ ! -x "$PY" ]]; then
  printf 'Python environment not found or not executable: %s\n' "$PY" >&2
  exit 1
fi
if [[ ! -f "$BASE/merged/predictions.jsonl" || ! -f "$RETRY8/predictions.jsonl" ]]; then
  printf 'Missing source predictions under %s or %s\n' "$BASE/merged" "$RETRY8" >&2
  exit 1
fi
if [[ -e "$UPDATED" ]]; then
  printf 'Output already exists; choose a new QWEN_UPDATED_DIR: %s\n' "$UPDATED" >&2
  exit 1
fi

mkdir "$UPDATED"
"$PY" - \
  "$BASE/merged/predictions.jsonl" \
  "$RETRY8/predictions.jsonl" \
  "$UPDATED/predictions.jsonl" <<'PY'
import json
import sys

base_path, retry_path, output_path = sys.argv[1:]

def load(path):
    records = {}
    with open(path, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            aid = row["aid"]
            if aid in records:
                raise ValueError(f"Duplicate aid in {path}: {aid}")
            records[aid] = row
    return records

base = load(base_path)
retry = load(retry_path)
failed = {aid for aid, row in base.items() if row.get("status") != "ok"}

if len(base) != 560:
    raise ValueError(f"Expected 560 original records, got {len(base)}")
if len(retry) != 8 or set(retry) != failed:
    raise ValueError(
        f"Retry IDs must exactly match the original failures; "
        f"found {len(retry)} retries and {len(failed)} original failures"
    )
if any(row.get("status") != "ok" for row in retry.values()):
    raise ValueError("At least one retry failed; refusing to combine")

base.update(retry)
with open(output_path, "x", encoding="utf-8") as result:
    for row in base.values():
        result.write(json.dumps(row) + "\n")

print(f"Wrote {len(base)} records, replacing {len(retry)} failed records.")
PY

"$PY" "$ROOT/run_llm_baseline.py" evaluate \
  --repo "$ROOT" \
  --model-path "$MODEL_PATH" \
  --served-model qwen38-27b \
  --base-url http://127.0.0.1:6541/v1 \
  --split all \
  --context-length 32768 \
  --max-output-tokens 16384 \
  --temperature 0 \
  --top-p 1 \
  --seed 1 \
  --thinking on \
  --reasoning-effort low \
  --output-dir "$UPDATED"

printf '\nUpdated result directory: %s\n' "$UPDATED"
python -m json.tool "$UPDATED/metrics.json"
python -m json.tool "$UPDATED/token_summary.json"
