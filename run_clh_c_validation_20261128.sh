#!/usr/bin/env bash
set -euo pipefail
cd /scratch/yz705/projects/CLH_reproduction
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
POINTER=/scratch/yz705/clh_c_validation_20261128_latest_path.txt
if [[ -e "$POINTER" ]]; then
  printf 'STOP: validation pointer already exists. Inspect the existing study: '
  cat "$POINTER"
  exit 1
fi
RECOVERY=$(cat /scratch/yz705/clh_c_full_recovery_latest_path.txt)
VALIDATION=$(mktemp -d /scratch/yz705/clh_c_validation_20261128_XXXXXXXX)
printf '%s\n' "$VALIDATION" > "$POINTER"
.venv/bin/python run_clh_c_validation_20261128.py prepare \
  --development-recovery "$RECOVERY" --study-dir "$VALIDATION"
for ARM in C08 C24 COV8; do
  .venv/bin/python run_clh_c_validation_20261128.py worker \
    --study-dir "$VALIDATION" --arm "$ARM" --preflight
done
.venv/bin/python run_clh_c_validation_20261128.py launch \
  --study-dir "$VALIDATION" --session clh_benchmark
printf '\nValidation study: %s\n' "$VALIDATION"
printf 'Three detached tmux workers launched. No model services started or stopped.\n'
