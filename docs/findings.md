# Findings

Work done on 2026-12-19 on one NVIDIA RTX PRO 6000 Blackwell (96 GB), vLLM 0.35.0.

## 1. NVFP4 build

ModelOpt 0.49.0, `NVFP4_DEFAULT_CFG`, all language-model linear layers quantized; embeddings, per-layer embeddings,
LM head, vision and audio towers kept in BF16. Calibration: 512 samples (MedMCQA with explanations, PubMedQA,
UltraChat), 301,608 tokens.

| Benchmark (greedy, max 1,536 tokens) | BF16 | NVFP4 | Paired test |
|---|---|---|---|
| MedQA test (1,273) | 76.5% | 69.9% | z = 5.50 |
| MedMCQA validation sample (2,000) | 62.6% | 58.7% | z = 4.11 |
| PubMedQA labeled (1,000) | 76.2% | 75.1% | z = 1.04 |

About half the multiple-choice drop comes from NVFP4 reasoning longer and hitting the token cap. A third-party
NVFP4 build (Xylolabs) triggered vLLM's "global weight scale differs across parallel layers" warning; ours does not.

## 2. Drafter training

- 182,651 prompts from 7 public datasets (training splits only), answered by the NVFP4 model with
  `speculators regenerate-responses`: 229,851 rows, about 227M tokens, about 3.5 h.
- DFlash drafter: 3 layers, width 2,560, 160.6M trainable parameters, 64k draft vocabulary, target hidden states
  from layers 1, 11, 21, 31, 40. Trained online against frozen BF16 MedGemma: lr 3e-4 cosine, 2 epochs, about 5.5 h.
- Validation: loss 0.632, expected acceptance 3.19 (offline). Live acceptance: 2.41 on BF16, 2.32 on NVFP4.

## 3. Speed under realistic traffic (NVFP4 target)

Poisson arrivals, 600 held-out prompts, temperature 1.0. Median time per output token in ms.

| Setup | 1 req/s | 4 req/s | 8 req/s | 32 req/s | Tokens per cycle |
|---|---|---|---|---|---|
| No drafter | 8.4 | 9.0 | 10.0 | 20.9 | — |
| Our drafter, 6 tokens | 3.9 | 4.1 | 5.1 | 25.4 | 2.32 |
| Our drafter, 4 tokens | 3.9 | 4.1 | 4.8 | 27.4 | 2.24 |
| Our drafter, 15 tokens | 4.3 | 6.2 | 19.7 | 40.8 | 2.36 |
| Our drafter, 15 tokens + batch-size schedule | 4.1 | 4.8 | 9.4 | 24.9 | 2.37 |
| Google `gemma-4-E4B-it-assistant` (MTP), 4 tokens | 3.9 | 4.1 | 4.9 | 20.5 | 2.30 |
| vLLM n-gram, 5 tokens | 7.2 | 8.4 | 29.4 | 38.3 | 1.19 |

Full per-run results: `results/deploy/`. Google's Gemma 4 E4B assistant drafter is not officially supported for
MedGemma 2, but it loads and works on the E4B model; we did not measure its acceptance on plain Gemma 4 E4B, so how
much MedGemma's fine-tuning costs it is unknown.

## 4. Accuracy with the drafter

NVFP4 target, greedy, drafter at 15 tokens: MedQA 69.9% → 70.5%, MedMCQA 58.7% → 57.9%, PubMedQA 75.1% → 75.0%.
286 questions right only with the drafter, 294 only without (z = −0.33). Text is not word-for-word identical:
verifying several tokens per pass changes rounding, and vLLM's output without a drafter also changes with batch size
(0 of 60 greedy outputs matched between batch size 60 and 1).

## 5. Benefit, risks and lessons

**Benefit.** About 2× faster generation at low and moderate load with no accuracy cost. The larger benefit is the
pipeline: a drafter can be retrained in about 10 GPU-hours for any MedGemma fine-tune or new base model, while
vendor drafters exist only for vendor checkpoints. Google has
[no immediate plans](https://huggingface.co/google/medgemma-2-26B-A4B-it/discussions/1) for an official MedGemma 2
drafter.

**Risks.**
- At 32 requests/s the drafter is slower than no drafter; production needs a load-based limit.
- The claim that vendor drafters degrade on further fine-tunes is not yet measured.
- Retraining costs about one GPU-day per model release, and the tooling (vLLM, speculators) changes quickly.
- Outputs are equivalent, not token-identical, with and without the drafter.

**Lessons.**
1. Draft length matters more than drafter quality: 15 → 6 tokens turned a 2× slowdown at 8 req/s into a 2× speedup.
2. Benchmark under realistic load; at 1 request/s every setup looks good.
3. Check for vendor drafters first.
4. Trust live acceptance over the trainer's offline estimate (3.19 predicted, 2.3–2.4 measured).
5. NVFP4 costs real accuracy on this dense model; the drafter is the lossless speed lever.
6. speculators `--save-best` deletes everything in `--save-path` except the best checkpoint, including a log
   directory placed there; keep logs outside it.
7. On driver 580 / CUDA 13.0, the drafter needed `"attention_backend": "TRITON_ATTN"` to avoid a FlashAttention PTX
   error.
8. n-gram drafting does not help medical answers (1.19 tokens per cycle).

## Not done yet

- Acceptance of Google's drafter on plain Gemma 4 E4B (measures the fine-tune drift directly).
- BF16 vs NVFP4 speed under identical traffic on an otherwise idle GPU.
- The batch-size schedule with 6 draft tokens.
- Epoch 3 (training state for resuming was on the original machine only).
