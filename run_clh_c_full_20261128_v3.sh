#!/usr/bin/env bash
# Full development on three existing independent APIs. No hardware operations.
set -euo pipefail
umask 077
cd /scratch/yz705/projects/CLH_reproduction
OUT=$(mktemp -d /scratch/yz705/clh_c_full_v3_XXXXXXXX)
printf '%s\n' "$OUT" > /scratch/yz705/clh_c_full_v3_latest_path.txt
.venv/bin/python -m clh_c_full_20261128_v3.run prepare \
  --output-dir "$OUT" --cohort full \
  --reuse-pilot /scratch/yz705/clh_c_v2_pilot_koglbf1J \
  --pilot-recovery /scratch/yz705/clh_c_v2_recovery_W4uqgqQj \
  --c08-url "${C08_API_URL:-http://127.0.0.1:6546/v1}" \
  --c24-url "${C24_API_URL:-http://127.0.0.1:6548/v1}" \
  --cov8-url "${COV8_API_URL:-http://127.0.0.1:6547/v1}"
for ARM in C08 C24 COV8; do
  .venv/bin/python -m clh_c_full_20261128_v3.run worker \
    --study-dir "$OUT" --arm "$ARM" --preflight
done
.venv/bin/python -m clh_c_full_20261128_v3.launch --study-dir "$OUT"
printf '\nFull development directory: %s\n' "$OUT"
