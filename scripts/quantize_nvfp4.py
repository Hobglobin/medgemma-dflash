"""Quantize google/medgemma-2-E4B-it to NVFP4 with ModelOpt and export an HF checkpoint for vLLM.

Calibration: 512 chat-formatted samples (prompt + answer), half medical (MedMCQA with
explanations, PubMedQA long answers), half general chat (UltraChat). The vision tower,
audio tower, embeddings and lm_head stay in BF16.
"""
import argparse, copy, random

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint

p = argparse.ArgumentParser()
p.add_argument("--model", default="google/medgemma-2-E4B-it")
p.add_argument("--out", default="models/medgemma-2-E4B-it-NVFP4")
p.add_argument("--n", type=int, default=512)
p.add_argument("--seq", type=int, default=1024)
args = p.parse_args()
random.seed(0)

tok = AutoTokenizer.from_pretrained(args.model)
per = args.n // 4


def chat(user, assistant):
    return tok.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}], tokenize=False
    )


texts = []
mcq = load_dataset("openlifescienceai/medmcqa", split="train").shuffle(seed=0)
for r in mcq:
    if len(texts) >= per:
        break
    if not r.get("exp"):
        continue
    opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
    q = r["question"] + "\n" + "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(opts))
    texts.append(chat(q, f"Answer: {'ABCD'[r['cop']]}. {opts[r['cop']]}\n\n{r['exp']}"))

pq = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train").shuffle(seed=0).select(range(per))
for r in pq:
    ctx = " ".join(r["context"]["contexts"])
    texts.append(chat(f"Context: {ctx}\n\nQuestion: {r['question']}", r["long_answer"]))

uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=0).select(range(args.n - len(texts)))
for r in uc:
    texts.append(tok.apply_chat_template(r["messages"], tokenize=False))

random.shuffle(texts)
batches = [tok(t, return_tensors="pt", truncation=True, max_length=args.seq, add_special_tokens=False) for t in texts]
print(f"calibration samples: {len(batches)}, tokens: {sum(b.input_ids.shape[1] for b in batches)}")

model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()

cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
cfg["quant_cfg"] += [
    {"quantizer_name": "*audio_tower*", "enable": False},
    {"quantizer_name": "*embed_audio*", "enable": False},
]


@torch.no_grad()
def forward_loop(m):
    for i, b in enumerate(batches):
        m(**{k: v.cuda() for k, v in b.items()})
        if i % 64 == 0:
            print(f"  calib {i}/{len(batches)}", flush=True)


model = mtq.quantize(model, cfg, forward_loop)
mtq.print_quant_summary(model)

with torch.inference_mode():
    export_hf_checkpoint(model, export_dir=args.out)
tok.save_pretrained(args.out)
try:
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(args.model).save_pretrained(args.out)
except Exception as e:
    print("processor not saved:", e)
print("exported to", args.out)
