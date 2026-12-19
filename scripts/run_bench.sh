#!/usr/bin/env bash
# Serve the NVFP4 target (optionally with a DFlash drafter) and run bench_spec.py against it.
# Usage: run_bench.sh LABEL [DRAFTER_DIR] [NUM_SPEC_TOKENS] [GPU_MEM]
#   run_bench.sh baseline
#   run_bench.sh ep1 runs/drafter160/checkpoints/1 15 0.30
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL=$1; DRAFTER=${2:-}; K=${3:-15}; MEM=${4:-0.85}
PORT=8020
MODEL=sambit9238/medgemma-2-E4B-it-NVFP4
SPEC=()
if [ -n "$DRAFTER" ]; then
  SPEC=(--speculative-config "{\"method\": \"dflash\", \"model\": \"$DRAFTER\", \"num_speculative_tokens\": $K, \"attention_backend\": \"TRITON_ATTN\"}")
fi
.venv/bin/vllm serve "$MODEL" --host 127.0.0.1 --port $PORT --max-model-len 8192 \
  --gpu-memory-utilization "$MEM" --max-num-seqs 64 --limit-mm-per-prompt '{"image":0,"audio":0}' \
  "${SPEC[@]}" > logs/bench_server_$LABEL.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; grep -E "Error|error" logs/bench_server_$LABEL.log | tail -15; exit 1; }
  sleep 5
done
.venv/bin/python scripts/bench_spec.py --port $PORT --label "$LABEL" --out results/bench_$LABEL.json \
  --save-greedy results/greedy_$LABEL.json "${@:5}"
