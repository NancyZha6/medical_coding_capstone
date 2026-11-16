#!/usr/bin/env bash
# Optional launcher for the established dope-gpu2 serving environment.
# This script never stops an existing server or takes a busy GPU.
set -euo pipefail
umask 077
GPU_INDEX=${1:?GPU index required}
SERVER_PORT=${2:-6546}
CONTEXT_LENGTH=${3:-65536}
SERVING_ENV=/scratch/yz705/envs/qwen38-serving
MODEL_PATH=/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B
[[ "$GPU_INDEX" =~ ^[0-7]$ && "$SERVER_PORT" =~ ^[0-9]{4,5}$ && "$CONTEXT_LENGTH" =~ ^[0-9]+$ ]] || {
  printf 'Invalid GPU, port or context argument.\n'; exit 1;
}
"$SERVING_ENV/bin/python" - "$MODEL_PATH/config.json" "$CONTEXT_LENGTH" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    config = json.load(handle)
text = config.get('text_config') or config
native = text.get('max_position_embeddings') or config.get('max_position_embeddings')
requested = int(sys.argv[2])
if not isinstance(native, int) or not 32768 <= requested <= native:
    raise SystemExit(f'STOP: requested context {requested}; model config declares {native}. No RoPE override is applied.')
print(f'Model-declared context: {native}; requested serving context: {requested}')
PY
if [[ -n "$(ss -H -ltn "sport = :$SERVER_PORT")" ]]; then
  printf 'STOP: port %s is already listening; no server was started.\n' "$SERVER_PORT"
  exit 1
fi
GPU_UUID=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid,memory.used,utilization.gpu \
  --format=csv,noheader,nounits | awk -F', *' '$2 <= 16 && $3 == 0 {print $1}')
if [[ ! "$GPU_UUID" =~ ^GPU-[0-9a-fA-F-]+$ ]]; then
  printf 'STOP: GPU %s is not idle; no process was stopped.\n' "$GPU_INDEX"
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export TRITON_PTXAS_PATH="$SERVING_ENV/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas"
export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d /scratch/yz705/triton_gold_analysis_XXXXXXXX)
exec "$SERVING_ENV/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --dtype bfloat16 --host 127.0.0.1 --port "$SERVER_PORT" \
  --gpu-memory-utilization 0.90 --max-model-len "$CONTEXT_LENGTH" \
  --max-num-seqs 1 --generation-config vllm \
  --language-model-only --skip-mm-profiling \
  --attention-backend TRITON_ATTN --enforce-eager --reasoning-parser qwen3
