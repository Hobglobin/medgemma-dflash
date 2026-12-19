# Training pipeline

The scripts that produced the drafter, from quantizing MedGemma to the final benchmarks. Every script `cd`s to the
repository root first and uses relative paths (`models/`, `data/`, `runs/`, `results/`, `logs/`). By default the
serving and benchmark scripts use the published Hugging Face models (`sambit9238/medgemma-2-E4B-it-NVFP4`,
`sambit9238/medgemma-2-E4B-it-DFlash`); change the model variables at the top of each script to use local ones.

Total time on one RTX PRO 6000 Blackwell (96 GB): about 10 GPU-hours for data, training and checks.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python vllm==0.35.0 speculators==0.10.0 "nvidia-modelopt[hf]==0.49.0" tensorboard
.venv/bin/hf auth login   # MedGemma is gated: accept its terms on Hugging Face first
```

## Steps

| # | Script | What it does | Time |
|---|---|---|---|
| 1 | `scripts/quantize_nvfp4.py` | Optional: builds the NVFP4 MedGemma used to generate data and to serve (skip to use BF16 throughout) | ~1 h |
| 2 | `scripts/build_prompts.py` | Writes `data/prompts.jsonl`: 182,651 prompts from 7 public datasets, training splits only | minutes |
| 3 | `scripts/run_regen.sh` | Serves the target with vLLM and runs `speculators regenerate-responses`: the target answers every prompt (half at temperature 0, half at 1) | ~3.5 h |
| 4 | `scripts/run_train.sh` | `prepare-data` (tokenize, token frequencies for the 64k draft vocab), a vLLM hidden-state server for the frozen BF16 target, then `speculators.train` | ~2.7 h per epoch |
| 5 | `scripts/eval_quality.py`, `scripts/run_eval.sh` | MedQA / MedMCQA / PubMedQA accuracy, with `--spec-model <drafter dir>` to run with the drafter | ~6 min per run |
| 6 | `scripts/run_bench.sh`, `scripts/bench_spec.py` | Fixed-concurrency speed and acceptance benchmark | ~5 min |
| 7 | `scripts/run_deploy_bench.sh` | Poisson-arrival benchmark at several request rates with `vllm bench serve` | ~13 min per setup |
| — | `scripts/export_dataset.py` | Converts the step-3 output into the released Parquet dataset | minutes |
| — | `scripts/run_drift_test.sh` | BF16 MedGemma with and without the drafter (`RUNS="base_bf16 ours_bf16"`) | ~10 min |
| — | `scripts/check_divergence.py`, `scripts/greedy_det.py` | Output-identity checks: where greedy outputs diverge, and how vLLM output changes with batch size | minutes |
| — | `scripts/smoke_vllm.py` | Two-prompt smoke test of a model in vLLM | minutes |

`configs/drafter_layers_160m.json` holds the drafter's layer config (3 layers, width 2,560, MLP 3,840).
`scripts/speculators/launch_vllm.py` and `_provenance.py` come from the
[speculators](https://github.com/vllm-project/speculators) repository (Apache 2.0).

## Retraining for your own MedGemma

Point `VERIFIER` in `run_train.sh` and the model in `run_regen.sh` at your model, then run steps 3 and 4. Use your
own prompts in step 2 if you have them: the drafter learns the target's style on the prompts it sees.

## Lessons from this run

- **Keep the TensorBoard log directory outside `--save-path`.** With `--save-best`, speculators deletes everything
  in the save path except the best checkpoint, including logs, and the next log write crashes the run.
- **Benchmark with 4–6 draft tokens, not the block size.** With about 2.3 tokens accepted per cycle, 15 draft
  tokens made the server slower than no drafter above about 5 requests/s.
- **Trust live acceptance over the trainer's estimate.** Validation predicted 3.19 tokens per cycle; vLLM measured
  2.41 on BF16 and 2.32 on NVFP4.
- **`"attention_backend": "TRITON_ATTN"`** in the speculative config avoided a FlashAttention PTX/toolchain error
  on driver 580 / CUDA 13.0.
