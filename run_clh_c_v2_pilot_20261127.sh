#!/usr/bin/env bash
# Prepare and preflight both independent pilot arms before any generation.
set -euo pipefail
umask 077
PROJECT=/scratch/yz705/projects/CLH_reproduction
cd "$PROJECT"
OUT=$(mktemp -d /scratch/yz705/clh_c_v2_pilot_XXXXXXXX)
printf '%s\n' "$OUT" > /scratch/yz705/clh_c_v2_pilot_latest_path.txt
.venv/bin/python -m clh_c_development_20261127_v2.run prepare \
  --output-dir "$OUT" --cohort pilot \
  --c24-url "${C24_API_URL:-http://127.0.0.1:6546/v1}" \
  --cov8-url "${COV8_API_URL:-http://127.0.0.1:6547/v1}"
for ARM in C08 C24 COV8; do
  .venv/bin/python -m clh_c_development_20261127_v2.run worker \
    --study-dir "$OUT" --arm "$ARM" --preflight
done
.venv/bin/python -m clh_c_development_20261127_v2.launch --study-dir "$OUT"
printf '\nPilot directory: %s\n' "$OUT"
