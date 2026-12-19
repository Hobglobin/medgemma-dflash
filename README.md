# MedGemma 2 E4B: NVFP4 build and DFlash speculative-decoding drafter

Code, results and notes for making [`google/medgemma-2-E4B-it`](https://huggingface.co/google/medgemma-2-E4B-it)
faster to serve with vLLM:

1. an **NVFP4 build** made with NVIDIA ModelOpt 0.49.0, and
2. a **160M-parameter DFlash drafter** trained on MedGemma's own answers, which roughly halves the time per output
   token at low and moderate load with no measurable change in accuracy.

| Artifact | Hugging Face |
|---|---|
| NVFP4 model | [sambit9238/medgemma-2-E4B-it-NVFP4](https://huggingface.co/sambit9238/medgemma-2-E4B-it-NVFP4) |
| DFlash drafter | [sambit9238/medgemma-2-E4B-it-DFlash](https://huggingface.co/sambit9238/medgemma-2-E4B-it-DFlash) |
| Training data (229,851 MedGemma answers) | [sambit9238/medgemma-2-E4B-it-regen-230k](https://huggingface.co/datasets/sambit9238/medgemma-2-E4B-it-regen-230k) |

## Results at a glance

Measured on one NVIDIA RTX PRO 6000 Blackwell (96 GB) with vLLM 0.35.0. Details in [docs/findings.md](docs/findings.md).

| | Value |
|---|---|
| Speedup with the drafter, BF16 MedGemma, 8 concurrent requests | 800 → 1,655 tok/s (2.07×), 9.5 → 4.2 ms per token |
| Time per token with the drafter, NVFP4 MedGemma, 1 / 4 / 8 req/s | 8.4 → 3.9, 9.0 → 4.1, 10.0 → 5.1 ms |
| Tokens accepted per draft cycle | 2.41 (BF16 target), 2.32 (NVFP4 target) |
| Accuracy with vs without the drafter (4,273 questions) | no significant change (paired z = −0.33) |
| NVFP4 vs BF16 accuracy | MedQA 69.9% vs 76.5%, MedMCQA 58.7% vs 62.6%, PubMedQA 75.1% vs 76.2% |
| Checkpoint size, NVFP4 vs BF16 | 10.2 GB vs 16.0 GB |

At 32 requests/s the drafter makes generation slower than no drafter, so limit speculation under heavy load.

## Quick start

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python vllm==0.35.0 speculators==0.10.0 "nvidia-modelopt[hf]==0.49.0" tensorboard
.venv/bin/hf auth login     # MedGemma is gated: accept its terms on Hugging Face first

.venv/bin/vllm serve google/medgemma-2-E4B-it \
  --speculative-config '{"method": "dflash", "model": "sambit9238/medgemma-2-E4B-it-DFlash",
                         "num_speculative_tokens": 6, "attention_backend": "TRITON_ATTN"}'
```

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | The full pipeline: quantization, prompt building, data generation, training, evaluation, benchmarks |
| `configs/drafter_layers_160m.json` | Drafter layer config (3 layers, width 2,560, MLP 3,840) |
| `results/deploy/` | Request-rate benchmark (`vllm bench serve` JSON per setup and rate) and `SUMMARY.md` |
| `results/drift/` | BF16 MedGemma with and without the drafter |
| `results/bench/` | Fixed-concurrency benchmarks and greedy outputs used for the output-identity checks |
| `results/eval/` | Per-question MedQA / MedMCQA / PubMedQA results (gzipped JSON) for BF16, NVFP4 and NVFP4 + drafter |
| `docs/pipeline.md` | Step-by-step pipeline guide with timings |
| `docs/findings.md` | Benchmarks, benefit, risks and lessons learned |
| `docs/hf_field_report.md` | Draft field report for the MedGemma 2 MTP discussion on Hugging Face |
| `docs/model-cards/` | Copies of the three Hugging Face cards |

All scripts run from the repository root (they `cd` there themselves) and use relative paths: `models/`, `data/`,
`runs/`, `checkpoints/`, `results/`, `logs/`. Large artifacts are git-ignored; by default the scripts use the
published Hugging Face models.

## Reproduce

See [docs/pipeline.md](docs/pipeline.md). In short, about 10 GPU-hours on one 96 GB Blackwell GPU:

```bash
.venv/bin/python scripts/quantize_nvfp4.py            # optional, ~1 h: NVFP4 build into models/
.venv/bin/python scripts/build_prompts.py             # 182,651 prompts into data/prompts.jsonl
scripts/run_regen.sh                                  # ~3.5 h: the target answers every prompt
scripts/run_train.sh                                  # ~2.7 h per epoch (we used 2)
scripts/run_eval.sh                                   # accuracy, BF16 vs NVFP4
scripts/run_deploy_bench.sh                           # request-rate benchmark
```

To train a drafter for your own MedGemma fine-tune, point the target model in `run_regen.sh` and `VERIFIER` in
`run_train.sh` at it.

## Hardware and software used

- NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), driver 580, CUDA 13.0 runtime
- Python 3.12, torch 2.14.0+cu130, vLLM 0.35.0, speculators 0.10.0, nvidia-modelopt 0.49.0, transformers 5.23.0

## License

Code in this repository: Apache 2.0 (see `LICENSE`). `scripts/speculators/launch_vllm.py` and `_provenance.py` are
from [vllm-project/speculators](https://github.com/vllm-project/speculators), also Apache 2.0.

The models and dataset on Hugging Face are MedGemma derivatives governed by Google's
[Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms). They are
not intended for clinical use without validation.
