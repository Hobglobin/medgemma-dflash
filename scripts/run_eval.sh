#!/usr/bin/env bash
# BF16 vs our NVFP4 build, run one after the other (shares the GPU with the regeneration server).
set -uo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/eval_quality.py google/medgemma-2-E4B-it results/eval_bf16.json --gpu-mem 0.3 > logs/eval_bf16.log 2>&1 || echo "bf16 eval failed"
.venv/bin/python scripts/eval_quality.py sambit9238/medgemma-2-E4B-it-NVFP4 results/eval_nvfp4.json --gpu-mem 0.3 > logs/eval_nvfp4.log 2>&1 || echo "nvfp4 eval failed"
echo done
