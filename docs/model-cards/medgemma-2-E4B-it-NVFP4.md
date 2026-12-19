---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model: google/medgemma-2-E4B-it
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - medgemma
  - gemma4
  - medical
  - nvfp4
  - modelopt
  - vllm
  - quantized
  - blackwell
---

# MedGemma 2 E4B-it — NVFP4 (ModelOpt, all text linears)

An NVFP4 (FP4 W4A4) checkpoint of MedGemma 2 E4B for **vLLM on NVIDIA Blackwell**. Every linear layer of the
language model is quantized. Embeddings, per-layer embeddings, `lm_head`, and the vision and audio towers stay in
BF16. Calibrated on medical and general chat data.

> **Quality note.** Unlike the MoE [26B-A4B experts-only build](https://huggingface.co/sambit9238/medgemma-2-26B-A4B-it-NVFP4),
> this dense model has no experts to quantize on their own, so attention and MLP are quantized too, and it loses
> accuracy on multiple-choice medical reasoning: **−6.6 pt on MedQA and −3.9 pt on MedMCQA** (both significant).
> PubMedQA is unchanged within noise. Check it on your own task before using it where accuracy matters.

| | BF16 original | **NVFP4 (this repo)** |
|---|---|---|
| Checkpoint size | 16.0 GB | **10.2 GB** (−36%) |
| Language-model linear layers | 8.06 GB | **2.24 GB** (3.6× smaller) |
| Weights read per decode step (layers + `lm_head`) | 9.4 GB | **3.6 GB** |
| MedQA-USMLE test (1,273) | 76.5% | **69.9%** (−6.6 pt) |
| MedMCQA validation (2,000-item sample) | 62.6% | **58.7%** (−3.9 pt) |
| PubMedQA labeled (1,000) | 76.2% | **75.1%** (−1.1 pt, not significant) |

Why the checkpoint only shrinks 36%: more than half of E4B is embeddings kept in BF16. The per-layer embeddings
alone are 5.64 GB. They're row lookups (about 21 KB read per token), so quantizing them would save memory but not
decode time. vLLM's NVFP4 path also only covers linear layers.

## Quantization recipe

- Tool: NVIDIA Model Optimizer **0.49.0**, `mtq.NVFP4_DEFAULT_CFG` (max calibration), exported with
  `export_hf_checkpoint`.
- **Quantized:** all language-model linears, i.e. `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`,
  `per_layer_input_gate`, `per_layer_projection` and `per_layer_model_projection`. These have NVFP4 weights (E2M1,
  block 16, FP8-E4M3 block scales, FP32 global scale) and NVFP4 activations (static per-tensor `input_scale`). q/k/v
  share one global scale, so vLLM fuses them without the *"global weight scale differs across parallel layers"*
  accuracy warning.
- **Kept BF16:** embeddings (`embed_tokens`, `embed_tokens_per_layer`), `lm_head` (tied), all norms, vision tower
  and `embed_vision`, audio tower and `embed_audio`.
- **KV cache:** not quantized (BF16).
- **Calibration:** 512 chat-template samples with answers, ≤1024 tokens, 301,608 tokens in total: MedMCQA *train*
  with explanations (128), PubMedQA artificial (128), UltraChat 200k (256). No evaluation items were used.

## Usage (vLLM)

Tested with vLLM `0.35.0` (CUDA 13) on an RTX PRO 6000 Blackwell Server Edition.

```bash
vllm serve sambit9238/medgemma-2-E4B-it-NVFP4 \
  --served-model-name medgemma \
  --max-model-len 8192 \
  --max-num-seqs 64
```

vLLM picks `CutlassNvFp4LinearKernel` for the quantized linears. Gemma 4 E4B has mixed head dimensions (256 for
sliding layers, 512 for global ones), so vLLM uses the `TRITON_ATTN` backend. You need an NVFP4-capable GPU
(Blackwell: B200/GB200/RTX PRO 6000/RTX 50xx/GB10).

### Faster generation with speculative decoding

A matching DFlash drafter, [sambit9238/medgemma-2-E4B-it-DFlash](https://huggingface.co/sambit9238/medgemma-2-E4B-it-DFlash),
roughly halves the time per output token at low and moderate load without changing accuracy:

```bash
vllm serve sambit9238/medgemma-2-E4B-it-NVFP4 \
  --speculative-config '{"method": "dflash", "model": "sambit9238/medgemma-2-E4B-it-DFlash",
                         "num_speculative_tokens": 6, "attention_backend": "TRITON_ATTN"}'
```

| Median time per output token (Poisson arrivals, temperature 1) | 1 req/s | 4 req/s | 8 req/s |
|---|---|---|---|
| This model alone | 8.4 ms | 9.0 ms | 10.0 ms |
| With the drafter (6 draft tokens) | 3.9 ms | 4.1 ms | 5.1 ms |

At 32 requests/s the drafter makes generation slower (25.4 vs 20.9 ms), so limit speculation under heavy load. See
the drafter's card for the full benchmark and the accuracy check.

## Evaluation

Both models ran on the same machine with the same vLLM `0.35.0` build and the same settings: greedy decoding
(temperature 0), at most 1,536 new tokens, and a short chain-of-thought prompt ending in a parsed `Answer: X` line.
The item sets were identical and fixed: the full MedQA-USMLE 4-option test split, a seeded 2,000-item sample of
MedMCQA validation, and PubMedQA `pqa_labeled`.

| Task | BF16 | NVFP4 | Δ | BF16-only correct | NVFP4-only correct | McNemar z |
|---|---|---|---|---|---|---|
| MedQA | 76.5% | 69.9% | −6.6 | 156 | 72 | 5.50 |
| MedMCQA | 62.6% | 58.7% | −3.9 | 220 | 141 | 4.11 |
| PubMedQA | 76.2% | 75.1% | −1.1 | 52 | 41 | 1.04 |

About half of the MCQ drop comes from the NVFP4 model reasoning for longer and hitting the 1,536-token cap before
giving an answer (MedQA: 147 vs 93 unparsed). On items where both models gave an answer, the gap is smaller but
still there: MedQA 84.0% vs 80.5%, MedMCQA 65.5% vs 62.9%.

Speed without a drafter is in the table under *Faster generation with speculative decoding* above. BF16 and NVFP4
speed have not been compared under the same traffic.

## Intended use and limitations

This is a quantized copy of MedGemma 2 E4B-it and carries all of the original model's intended-use statements,
limitations and safety guidance. See the [original model card](https://huggingface.co/google/medgemma-2-E4B-it).
It's meant for developers building health AI applications. It isn't a medical device, and you shouldn't use its
outputs for clinical decisions without independent validation.

Use is governed by the [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).
