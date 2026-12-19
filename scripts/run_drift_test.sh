#!/usr/bin/env bash
# 2x2(+1) drift test: acceptance of Google's Gemma 4 assistant (K=4) and our DFlash drafter (K=6)
# on Gemma 4 E4B (BF16), MedGemma 2 E4B (BF16) and our NVFP4 MedGemma. Same prompts, temp 1, conc 8.
set -uo pipefail
cd "$(dirname "$0")/.."
PORT=8040; OUT=results/drift; mkdir -p $OUT logs/drift
GOOGLE='{"method":"mtp","model":"google/gemma-4-E4B-it-assistant","num_speculative_tokens":4}'
OURS='{"method":"dflash","model":"sambit9238/medgemma-2-E4B-it-DFlash","num_speculative_tokens":6,"attention_backend":"TRITON_ATTN"}'
metrics() { curl -s http://127.0.0.1:$PORT/metrics | python3 -c "
import sys,re
t=sys.stdin.read(); g=lambda n: sum(float(x) for x in re.findall(r'^vllm:'+n+r'(?:\{[^}]*\})? ([0-9.e+]+)$',t,re.M))
print(g('spec_decode_num_drafts_total'), g('spec_decode_num_accepted_tokens_total'))"; }
run() { # label target drafter_json
  local label=$1 target=$2 spec=$3
  .venv/bin/vllm serve "$target" --host 127.0.0.1 --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.6 \
    --max-num-seqs 32 --limit-mm-per-prompt '{"image":0,"audio":0}' ${spec:+--speculative-config "$spec"} > logs/drift/server_$label.log 2>&1 &
  local S=$! ok=0
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && { ok=1; break; }; kill -0 $S 2>/dev/null || break; sleep 5; done
  if [ $ok != 1 ]; then echo "$label: server failed"; grep -E "Error" logs/drift/server_$label.log | tail -4 | cut -c1-200; kill $S 2>/dev/null; wait $S 2>/dev/null; return; fi
  local m0; m0=$(metrics)
  .venv/bin/vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:$PORT \
    --model "$target" --dataset-name custom --dataset-path data/deploy_prompts.jsonl --custom-output-len 1024 \
    --num-prompts 192 --request-rate inf --max-concurrency 8 --seed 0 --disable-shuffle --temperature 1.0 --top-p 0.95 --top-k 64 \
    --save-result --result-dir $OUT --result-filename $label.json > logs/drift/bench_$label.log 2>&1
  local m1; m1=$(metrics)
  python3 - "$label" "$m0" "$m1" <<'PY'
import sys
l=sys.argv[1]; a=list(map(float,sys.argv[2].split())); b=list(map(float,sys.argv[3].split())); d=b[0]-a[0]
import json
r=json.load(open(f"results/drift/{l}.json"))
acc=f"acceptance {1+(b[1]-a[1])/d:.3f}" if d>0 else "no drafter"
print(f"{l:24s} {acc:18s} output {r['output_throughput']:.0f} tok/s, median TPOT {r['median_tpot_ms']:.1f} ms")
PY
  kill $S; wait $S 2>/dev/null
}
MG=google/medgemma-2-E4B-it
case "${RUNS:-ours_bf16}" in *) ;; esac
for r in ${RUNS:-ours_bf16}; do
  case $r in
    ours_bf16) run ours_on_medgemma_bf16 $MG "$OURS" ;;
    base_bf16) run base_medgemma_bf16 $MG "" ;;
  esac
done
echo ALL_DONE
