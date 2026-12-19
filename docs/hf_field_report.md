# Draft: field report for the MedGemma 2 MTP discussion

For https://huggingface.co/google/medgemma-2-26B-A4B-it/discussions/1. Not posted. Review and post it yourself.

---

Field report as requested above, for **MedGemma 2 E4B-it** (not 26B-A4B), in case it helps others here.

Since there's no official drafter for MedGemma 2, I trained a DFlash drafter on MedGemma 2 E4B's own answers and
released it with the data and scripts, so it can be retrained for other MedGemma fine-tunes:

- Drafter: https://huggingface.co/sambit9238/medgemma-2-E4B-it-DFlash
- Data (229,851 MedGemma answers): https://huggingface.co/datasets/sambit9238/medgemma-2-E4B-it-regen-230k

**Setup:** 1× RTX PRO 6000 Blackwell (96 GB), vLLM 0.35.0, 6 draft tokens. Prompts held out from training
(MedQA test, PubMedQA labeled, UltraChat test), temperature 1.0.

| | Without drafter | With drafter |
|---|---|---|
| BF16 MedGemma 2 E4B, 8 concurrent requests | 800 tok/s, 9.5 ms/token | 1,655 tok/s, 4.2 ms/token |
| NVFP4 build, 1 req/s (Poisson) | 8.4 ms/token | 3.9 ms/token |
| NVFP4 build, 8 req/s (Poisson) | 10.0 ms/token | 5.1 ms/token |
| NVFP4 build, 32 req/s (Poisson, overloaded) | 20.9 ms/token | 25.4 ms/token (slower) |

Tokens accepted per draft cycle: 2.41 on BF16, 2.32 on NVFP4. Accuracy on MedQA / MedMCQA / PubMedQA (4,273
questions) was unchanged with the drafter (paired test z = −0.33).

Notes: use 4–6 draft tokens (15 was slower than no drafter above ~5 req/s), and limit speculation under heavy load.
On driver 580 / CUDA 13.0 I needed `"attention_backend": "TRITON_ATTN"` in the speculative config.

<!-- Optional paragraph, only if you want to include the Gemma 4 assistant comparison (left out of the model card):
For comparison, google/gemma-4-E4B-it-assistant (MTP, 4 tokens) also loads on MedGemma 2 E4B and gave 2.30 tokens
per cycle on the NVFP4 build: 3.9 / 4.1 / 4.9 / 20.5 ms per token at 1 / 4 / 8 / 32 req/s. I haven't measured it on
plain Gemma 4 E4B, so I can't say how much MedGemma's fine-tuning costs it.
-->
