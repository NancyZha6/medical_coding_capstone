#!/usr/bin/env bash
# Run only on the lab server, after GPU allocation is confirmed.
set -euo pipefail
ROOT=/scratch/yz705/projects/CLH_reproduction
ENV=/scratch/yz705/envs/qwen38-serving
OLD="$ROOT/baseline_results/qwen38_27b_all_16k_20261016_030640"
cd "$ROOT"

case "${1:-}" in
  server)
    GPU=${2:?GPU required}
    PORT=${3:?port required}
    export TRITON_PTXAS_PATH="$ENV/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas"
    export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
    export TRITON_CACHE_DIR
    TRITON_CACHE_DIR=$(mktemp -d /scratch/yz705/triton_qwen_parallel_XXXXXX)
    export CUDA_VISIBLE_DEVICES="$GPU"
    exec "$ENV/bin/vllm" serve \
      /netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B \
      --served-model-name qwen38-27b --tensor-parallel-size 1 \
      --dtype bfloat16 --host 127.0.0.1 --port "$PORT" \
      --gpu-memory-utilization 0.90 --max-model-len 32768 \
      --max-num-seqs 1 --generation-config vllm \
      --language-model-only --skip-mm-profiling \
      --attention-backend TRITON_ATTN --enforce-eager --reasoning-parser qwen3
    ;;
  worker|merge)
    MODE=$1
    BATCH=${2:?absolute batch output directory required}
    PY="$ROOT/.venv/bin/python"
    COMMON=(--model-path /netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B
      --served-model qwen38-27b --split all --context-length 32768
      --max-output-tokens 16384 --temperature 0 --top-p 1 --seed 1
      --timeout 1800 --thinking on --reasoning-effort low)
    if [[ "$MODE" == worker ]]; then
      INDEX=${3:?worker index 0,1,2 required}
      case "$INDEX" in
        0) PORT=6541 ;;
        1) PORT=6542 ;;
        2) PORT=6543 ;;
        *) echo 'Invalid worker index' >&2; exit 1 ;;
      esac
      exec "$PY" -u run_llm_baseline.py run "${COMMON[@]}" \
        --base-url "http://127.0.0.1:$PORT/v1" \
        --shard-count 3 --shard-index "$INDEX" --exclude-results "$OLD" \
        --output-dir "$BATCH/worker_$INDEX"
    else
      exec "$PY" run_llm_baseline.py merge "${COMMON[@]}" \
        --base-url http://127.0.0.1:6541/v1 --output-dir "$BATCH/merged" \
        --merge-from "$OLD" "$BATCH/worker_0" "$BATCH/worker_1" "$BATCH/worker_2"
    fi
    ;;
  *) echo 'Usage: bash start_qwen_parallel.sh server GPU PORT | worker BATCH INDEX | merge BATCH' >&2; exit 1 ;;
esac
