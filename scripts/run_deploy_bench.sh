#!/usr/bin/env bash
# Deployment-style benchmark: Poisson arrivals at increasing request rates, model-default sampling,
# natural response lengths (cap 1024). One vLLM server per config; vllm bench serve per rate.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=sambit9238/medgemma-2-E4B-it-NVFP4; PORT=8030; OUT=results/deploy; mkdir -p $OUT logs/deploy
RATES="${RATES:-0.5 1 2 4 6 8 12 inf}"
declare -A CFG
CFG[baseline]=""
CFG[dflash15]='{"method":"dflash","model":"sambit9238/medgemma-2-E4B-it-DFlash","num_speculative_tokens":15,"attention_backend":"TRITON_ATTN"}'
CFG[dflash_dyn]='{"method":"dflash","model":"sambit9238/medgemma-2-E4B-it-DFlash","num_speculative_tokens":15,"attention_backend":"TRITON_ATTN","num_speculative_tokens_per_batch_size":[[1,16,15],[17,40,7],[41,256,0]]}'
CFG[dflash4]='{"method":"dflash","model":"sambit9238/medgemma-2-E4B-it-DFlash","num_speculative_tokens":4,"attention_backend":"TRITON_ATTN"}'
CFG[dflash6]='{"method":"dflash","model":"sambit9238/medgemma-2-E4B-it-DFlash","num_speculative_tokens":6,"attention_backend":"TRITON_ATTN"}'
CFG[gemma_mtp4]='{"method":"mtp","model":"google/gemma-4-E4B-it-assistant","num_speculative_tokens":4}'
CFG[ngram5]='{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4,"prompt_lookup_min":2}'
metrics() { curl -s http://127.0.0.1:$PORT/metrics | python3 -c "
import sys,re
t=sys.stdin.read(); g=lambda n: sum(float(x) for x in re.findall(r'^vllm:'+n+r'(?:\{[^}]*\})? ([0-9.e+]+)$',t,re.M))
print(g('spec_decode_num_drafts_total'), g('spec_decode_num_accepted_tokens_total'))"; }
for name in ${CONFIGS:-baseline dflash15 dflash_dyn gemma_mtp4 ngram5}; do
  SPEC=(); [ -n "${CFG[$name]}" ] && SPEC=(--speculative-config "${CFG[$name]}")
  .venv/bin/vllm serve "$MODEL" --host 127.0.0.1 --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --max-num-seqs 256 --limit-mm-per-prompt '{"image":0,"audio":0}' "${SPEC[@]}" > logs/deploy/server_$name.log 2>&1 &
  S=$!; ok=0
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && { ok=1; break; }; kill -0 $S 2>/dev/null || break; sleep 5; done
  if [ $ok != 1 ]; then echo "$name: server failed"; grep -E "Error" logs/deploy/server_$name.log | tail -5; kill $S 2>/dev/null; wait $S 2>/dev/null; continue; fi
  for r in $RATES; do
    if [ $r = inf ]; then N=600; EXTRA=(--max-concurrency 128); else N=$(python3 -c "print(min(600,max(48,int($r*75))))"); EXTRA=(); fi
    m0=$(metrics)
    .venv/bin/vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:$PORT \
      --model "$MODEL" --dataset-name custom --dataset-path data/deploy_prompts.jsonl --custom-output-len 1024 \
      --num-prompts $N --request-rate $r "${EXTRA[@]}" --seed 0 --temperature 1.0 --top-p 0.95 --top-k 64 \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      --save-result --result-dir $OUT --result-filename ${name}_rate${r}.json > logs/deploy/bench_${name}_rate${r}.log 2>&1
    m1=$(metrics)
    python3 - "$OUT/${name}_rate${r}.json" "$m0" "$m1" <<'PY'
import json,sys
p=sys.argv[1]; d0=list(map(float,sys.argv[2].split())); d1=list(map(float,sys.argv[3].split()))
try: d=json.load(open(p))
except Exception as e: print(p,'missing',e); sys.exit()
dr=d1[0]-d0[0]; d['acceptance_length']=1+(d1[1]-d0[1])/dr if dr>0 else None; json.dump(d,open(p,'w'))
print(p.split('/')[-1], 'tput', round(d.get('output_throughput',0)), 'tpot_p50', round(d.get('median_tpot_ms',0),1), 'ttft_p50', round(d.get('median_ttft_ms',0)), 'e2e_p50', round(d.get('median_e2el_ms',0)), 'accept', d['acceptance_length'])
PY
  done
  kill $S; wait $S 2>/dev/null
done
echo ALL_DONE
