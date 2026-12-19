# Deployment benchmark — MedGemma 2 E4B NVFP4, vLLM 0.35, RTX PRO 6000 (2026-12-19)
Poisson arrivals, 600 held-out prompts (MedQA/PubMedQA/UltraChat), temp 1.0 / top-p 0.95 / top-k 64, max 1024 tokens.
Median TPOT (ms) [throughput tok/s at 32 req/s]; acceptance = tokens per cycle.

| setup                  | 1 req/s | 4 req/s | 8 req/s | 32 req/s | tput@32 | accept |
|------------------------|---------|---------|---------|----------|---------|--------|
| baseline (no drafter)  | 8.4     | 9.0     | 10.0    | 20.9     | 9100    | -      |
| ours DFlash K=15       | 4.3     | 6.2     | 19.7    | 40.8     | 4707    | 2.36   |
| ours K=15 + dyn cutoff | 4.1     | 4.8     | 9.4     | 24.9     | 8287    | 2.37   |
| ours DFlash K=6        | 3.9     | 4.1     | 5.1     | 25.4     | 7079    | 2.32   |
| ours DFlash K=4        | 3.9     | 4.1     | 4.8     | 27.4     | 6923    | 2.24   |
| Google gemma-4-E4B-it-assistant MTP K=4 | 3.9 | 4.1 | 4.9 | 20.5 | 8628 | 2.30 |
| ngram K=5              | 7.2     | 8.4     | 29.4    | 38.3     | 5125    | 1.19   |
Raw per-run JSON in results/deploy/, logs in logs/deploy/, script scripts/run_deploy_bench.sh.
