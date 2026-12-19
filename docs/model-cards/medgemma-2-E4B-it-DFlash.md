---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model: google/medgemma-2-E4B-it
library_name: speculators
tags:
  - medgemma
  - gemma4
  - medical
  - speculative-decoding
  - dflash
  - vllm
  - speculators
datasets:
  - sambit9238/medgemma-2-E4B-it-regen-230k
---

# MedGemma 2 E4B-it — DFlash speculative-decoding drafter

A 160M-parameter [DFlash](https://github.com/z-lab/dflash) drafter for
[`google/medgemma-2-E4B-it`](https://huggingface.co/google/medgemma-2-E4B-it). Served next to MedGemma in vLLM, it
makes generation **about 2× faster at low and moderate load** without changing the model: MedGemma checks every
drafted token and keeps only the ones it would have produced itself.

There is no official speculative-decoding drafter for MedGemma 2. Google's Gemma 4 assistant drafters are
[not officially supported for MedGemma 2](https://huggingface.co/google/medgemma-2-26B-A4B-it/discussions/1), and
Google has no immediate plans to release one. This drafter was trained on MedGemma 2 E4B's own answers, and the
[training data](https://huggingface.co/datasets/sambit9238/medgemma-2-E4B-it-regen-230k) and
[training scripts](./training) are released with it, so you can retrain it for your own MedGemma fine-tune.

| Measured on one RTX PRO 6000 Blackwell, vLLM 0.35 | No drafter | **With this drafter** |
|---|---|---|
| BF16 MedGemma, 8 concurrent requests: output throughput | 800 tok/s | **1,655 tok/s (2.07×)** |
| BF16 MedGemma, 8 concurrent requests: median time per token | 9.5 ms | **4.2 ms** |
| Tokens accepted per draft cycle (BF16 target, temperature 1) | — | **2.41** |
| MedQA / MedMCQA / PubMedQA accuracy (NVFP4 target, greedy) | 69.9 / 58.7 / 75.1% | 70.5 / 57.9 / 75.0% (no significant change) |

> **Use 6 draft tokens, and limit speculation under heavy load.** At 32 requests/s on one GPU this drafter makes the
> server *slower* than no drafter (see [Results](#results)). Below about 8 requests/s it is about 2× faster.

## Quick start (vLLM)

```bash
vllm serve google/medgemma-2-E4B-it \
  --speculative-config '{"method": "dflash", "model": "sambit9238/medgemma-2-E4B-it-DFlash",
                         "num_speculative_tokens": 6, "attention_backend": "TRITON_ATTN"}'
```

- **Target model.** Works with the BF16 original and with the
  [NVFP4 build](https://huggingface.co/sambit9238/medgemma-2-E4B-it-NVFP4) (swap the model path). On NVFP4,
  acceptance is about 4% lower (2.32 vs 2.41 tokens per cycle).
- **`attention_backend: TRITON_ATTN`.** On our machine (driver 580 / CUDA 13.0) the drafter's default
  FlashAttention kernels failed with `the provided PTX was compiled with an unsupported toolchain`. The target
  already uses Triton attention for Gemma 4. You may not need this setting on other setups.
- **High load.** vLLM 0.35 can change the draft length by batch size, for example
  `"num_speculative_tokens_per_batch_size": [[1, 16, 6], [17, 40, 3], [41, 256, 0]]`. We tested this schedule
  only with 15 draft tokens (see Results), not with 6.
- Text only: the drafter sees text tokens, not image or audio embeddings.

## Results

### Speed under realistic traffic (NVFP4 target)

Poisson arrivals, 600 held-out prompts (MedQA test, PubMedQA labeled, UltraChat test, none used in training),
temperature 1.0 / top-p 0.95 / top-k 64, answers up to 1,024 tokens. Median time per output token in ms (lower is
better).

| Setup | 1 req/s | 4 req/s | 8 req/s | 32 req/s | Tokens per cycle |
|---|---|---|---|---|---|
| No drafter | 8.4 | 9.0 | 10.0 | 20.9 | — |
| **This drafter, 6 tokens** | **3.9** | **4.1** | **5.1** | 25.4 | 2.32 |
| This drafter, 4 tokens | 3.9 | 4.1 | 4.8 | 27.4 | 2.24 |
| This drafter, 15 tokens | 4.3 | 6.2 | 19.7 | 40.8 | 2.36 |
| This drafter, 15 tokens + batch-size schedule | 4.1 | 4.8 | 9.4 | 24.9 | 2.37 |
| vLLM n-gram, 5 tokens | 7.2 | 8.4 | 29.4 | 38.3 | 1.19 |

- **Up to 8 requests/s** this drafter with 6 tokens halves the time per token.
- **Under overload** (32 requests/s) the drafter's own compute (a 2,560-wide model) competes with real requests,
  and time per token rises above the no-drafter level. Limit or turn off speculation at that load.
- **Long drafts do not pay off.** About 2.3 tokens are accepted per cycle, so with 15 tokens most of the
  verification work is thrown away.

### Accuracy

DFlash keeps only tokens the target would have chosen itself. To check this end to end, we ran MedQA (1,273),
MedMCQA (2,000-item validation sample) and PubMedQA (1,000) on the NVFP4 target with and without the drafter
(greedy decoding; drafter at 15 tokens).

| Benchmark | Without drafter | With drafter | Right only with / only without | Paired test |
|---|---|---|---|---|
| MedQA | 69.9% | 70.5% | 105 / 97 | z = 0.56 |
| MedMCQA | 58.7% | 57.9% | 139 / 154 | z = −0.88 |
| PubMedQA | 75.1% | 75.0% | 42 / 43 | z = −0.11 |
| All 4,273 | | | 286 / 294 | z = −0.33 |

The text is not word-for-word identical with and without the drafter. Verifying several tokens in one pass runs
different matrix shapes, so near-tied tokens can flip with NVFP4 or BF16 rounding. vLLM's output without a drafter
also changes with batch size on this setup. Accuracy is unchanged.

## Model details

| | |
|---|---|
| Architecture | DFlash block-diffusion drafter (speculators 0.10 `DFlashDraftModel`), 3 Qwen3-style layers (2 sliding-window, 1 full attention) |
| Width | hidden 2,560, MLP 3,840, 8 heads × 256, 2 KV heads |
| Trainable parameters | 160.6M |
| File | 329M parameters in BF16 (657 MB): includes a 65,536-row draft-vocabulary slice of MedGemma's LM head |
| Target hidden states | layers 1, 11, 21, 31 and 40 of MedGemma's 42 |
| Block size | 16 (use 4–6 draft tokens) |
| Draft vocabulary | 65,536 most frequent tokens of the training answers (99.99% of answer tokens), mapped to MedGemma's 262,144 |

## Training

- **Data:** [sambit9238/medgemma-2-E4B-it-regen-230k](https://huggingface.co/datasets/sambit9238/medgemma-2-E4B-it-regen-230k),
  229,851 answers generated by MedGemma 2 E4B (our NVFP4 build) to 182,644 medical and general prompts. About
  227M tokens.
- **Target during training:** BF16 `google/medgemma-2-E4B-it` (frozen), serving hidden states through vLLM.
- **Schedule:** learning rate 3e-4, cosine, 2% warm-up, sequence packing to 8,192 tokens. Planned for 3 epochs and
  stopped after 2 (55,167 steps), about 5.5 hours on one RTX PRO 6000.
- **Validation (10% held out):** loss 0.632, first drafted token correct 73%, expected acceptance length 3.19
  (offline estimate; live serving measured 2.41 on BF16 and 2.32 on NVFP4).

To retrain for your own MedGemma version, see [`training/`](./training) or the full project repository,
[github.com/Hobglobin/medgemma-dflash](https://github.com/Hobglobin/medgemma-dflash), which also has every benchmark
result and the per-question evaluation outputs.

## Limitations

- Trained for `google/medgemma-2-E4B-it`. On a further fine-tuned model, acceptance will drop. Retrain it on
  that model's own answers with the scripts in `training/`.
- Speed numbers come from one GPU, one vLLM version and one prompt mix. Measure on your own traffic.
- Under heavy load it can make generation slower than no drafter; see the quick-start note.

## Terms of use

This drafter contains weights from MedGemma (a slice of its LM head) and was trained on MedGemma outputs, so it is a
MedGemma Model Derivative. Its use is governed by the
[Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms),
the same as MedGemma. It does not change what MedGemma outputs or what MedGemma is suitable for. See Google's
[MedGemma model card](https://huggingface.co/google/medgemma-2-E4B-it) for intended use and limitations. MedGemma
is not intended for direct clinical use without validation.
