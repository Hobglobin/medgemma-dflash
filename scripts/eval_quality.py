"""Quick quality check: one model on MedQA (test), MedMCQA (validation sample) and PubMedQA (labeled).

Greedy decoding with a short reasoning prompt, then the final 'Answer: X' is parsed.
Writes per-item predictions so two models can be compared item by item.
Usage: eval_quality.py MODEL_PATH OUT_JSON [--gpu-mem 0.3]
"""
import argparse, json, re

from datasets import load_dataset
from vllm import LLM, SamplingParams

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("out")
p.add_argument("--gpu-mem", type=float, default=0.3)
p.add_argument("--medmcqa-n", type=int, default=2000)
p.add_argument("--spec-model", default=None, help="DFlash drafter dir")
args = p.parse_args()

INSTR = "Think step by step briefly, then finish with a final line of the form 'Answer: X' where X is the {what}."
items = []  # (task, id, prompt, gold, valid_answers)

for i, r in enumerate(load_dataset("GBaker/MedQA-USMLE-4-options", split="test")):
    opts = "\n".join(f"{k}. {v}" for k, v in r["options"].items())
    items.append(("medqa", i, f"{r['question']}\n{opts}\n\n" + INSTR.format(what="option letter"), r["answer_idx"], "ABCD"))

mcq = load_dataset("openlifescienceai/medmcqa", split="validation").shuffle(seed=0).select(range(args.medmcqa_n))
for i, r in enumerate(mcq):
    opts = "\n".join(f"{l}. {r['op' + l.lower()]}" for l in "ABCD")
    items.append(("medmcqa", i, f"{r['question']}\n{opts}\n\n" + INSTR.format(what="option letter"), "ABCD"[r["cop"]], "ABCD"))

for i, r in enumerate(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")):
    ctx = " ".join(r["context"]["contexts"])
    items.append(("pubmedqa", i, f"Context: {ctx}\n\nQuestion: {r['question']}\n\n" + INSTR.format(what="one of yes, no or maybe"),
                  r["final_decision"], ("yes", "no", "maybe")))


def parse(text, valid):
    m = re.findall(r"Answer\s*[:：]\s*\**\s*\(?([A-Da-d]|yes|no|maybe)\b", text, flags=re.I)
    if not m:
        return None
    a = m[-1]
    return a.upper() if valid == "ABCD" else a.lower()


llm = LLM(model=args.model, max_model_len=6144, gpu_memory_utilization=args.gpu_mem, max_num_seqs=128,
          limit_mm_per_prompt={"image": 0, "audio": 0},
          **({"speculative_config": {"method": "dflash", "model": args.spec_model, "num_speculative_tokens": 15,
                                     "attention_backend": "TRITON_ATTN"}} if args.spec_model else {}))
outs = llm.chat([[{"role": "user", "content": it[2]}] for it in items], SamplingParams(temperature=0.0, max_tokens=1536))

res, summary = [], {}
for it, o in zip(items, outs):
    task, i, _, gold, valid = it
    pred = parse(o.outputs[0].text, valid)
    res.append({"task": task, "id": i, "gold": gold, "pred": pred, "text": o.outputs[0].text})
    s = summary.setdefault(task, {"n": 0, "correct": 0, "unparsed": 0})
    s["n"] += 1
    s["correct"] += pred == gold
    s["unparsed"] += pred is None
for t, s in summary.items():
    s["acc"] = round(s["correct"] / s["n"], 4)
print(json.dumps(summary, indent=1))
json.dump({"model": args.model, "summary": summary, "items": res}, open(args.out, "w"))
