#!/usr/bin/env bash
# Regenerate drafter training responses with the NVFP4 target served by vLLM.
# Resumable: rerun the script and finished rows are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=sambit9238/medgemma-2-E4B-it-NVFP4
PORT=8011

.venv/bin/vllm serve "$MODEL" --host 127.0.0.1 --port $PORT \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --max-num-seqs 1024 --max-cudagraph-capture-size 1024 \
  --limit-mm-per-prompt '{"image":0,"audio":0}' > logs/regen_server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -20 logs/regen_server.log; exit 1; }
  sleep 5
done
echo "server up"

.venv/bin/python -m speculators regenerate-responses \
  --endpoint http://127.0.0.1:$PORT/v1 --model "$MODEL" \
  --dataset data/prompts.jsonl --outfile data/regen_nvfp4.jsonl --resume \
  --concurrency 1024 --max-tokens 2048 \
  --temperature '{"0.0": 0.5, "1.0": 0.5}' --sampling-params '{"top_p": 0.95, "top_k": 64}' --seed 0
