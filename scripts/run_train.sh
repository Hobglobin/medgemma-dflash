#!/usr/bin/env bash
# Train the 160M DFlash drafter for medgemma-2-E4B-it (online mode, one GPU).
#  1. prepare-data: tokenized rows + token frequencies (for the 64k draft vocab)
#  2. BF16 target in vLLM with hidden-state capture at layers 1/11/21/31/40
#  3. speculators.train streams those hidden states and trains the drafter
# Resumable: training continues from the last checkpoint in runs/drafter160.
set -euo pipefail
cd "$(dirname "$0")/.."
VERIFIER=google/medgemma-2-E4B-it
LAYERS="1 11 21 31 40"
PORT=8012
HS=data/hs_cache   # transient; the trainer deletes each file after use

if [ ! -f data/prepared/token_freq.pt ]; then
  .venv/bin/python -m speculators prepare-data --model $VERIFIER --data data/regen_nvfp4.jsonl \
    --output data/prepared --seq-length 4096 --no-skip-token-freq > logs/prepare.log 2>&1
fi

mkdir -p $HS
.venv/bin/python scripts/speculators/launch_vllm.py train $VERIFIER \
  --target-layer-ids $LAYERS --hidden-states-path $HS \
  -- --port $PORT --gpu-memory-utilization 0.40 --max-model-len 4200 \
     --limit-mm-per-prompt '{"image":0,"audio":0}' > logs/train_vllm.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM died"; tail -30 logs/train_vllm.log; exit 1; }
  sleep 5
done
echo "hidden-state server up"

.venv/bin/torchrun --standalone --nproc_per_node 1 -m speculators.train \
  --speculator-type dflash --verifier-name-or-path $VERIFIER \
  --draft-config configs/drafter_layers_160m.json --target-layer-ids $LAYERS \
  --block-size 16 --draft-vocab-size 65536 \
  --data-path data/prepared --total-seq-len 8192 \
  --epochs 3 --lr 3e-4 --scheduler-type cosine --scheduler-warmup-ratio 0.02 \
  --vllm-endpoint http://127.0.0.1:$PORT/v1 --on-missing generate \
  --save-path runs/drafter160 --checkpoint-freq 1 --save-best \
  --logger tensorboard --log-dir runs/drafter160_tb --log-freq 50
