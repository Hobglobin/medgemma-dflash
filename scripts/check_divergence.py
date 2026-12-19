"""At each greedy divergence between baseline and spec runs, ask the target (no drafter)
for top-5 logprobs at the shared prefix to see whether the two choices were near-ties."""
import json, math, sys, urllib.request
from openai import OpenAI
sys.argv += []
port = 8020
base = json.load(open("results/greedy_baseline.json")); spec = json.load(open("results/greedy_ep2_full.json"))
# rebuild the same 60 prompts as bench_spec.py
from datasets import load_dataset
P = []
for r in load_dataset("GBaker/MedQA-USMLE-4-options", split="test").select(range(200)):
    P.append(r["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in r["options"].items()))
Q = [f"Context: {' '.join(r['context']['contexts'])}\n\nQuestion: {r['question']}" for r in load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train").select(range(200))]
C = [r["messages"][0]["content"] for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").select(range(200))]
prompts = [x for trio in zip(P, Q, C) for x in trio][:60]
cl = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x")
model = cl.models.list().data[0].id
gaps = []
for i, (a, b) in enumerate(zip(base, spec)):
    if a == b: continue
    n = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    cut = max(a.rfind(" ", 0, n), a.rfind("\n", 0, n))
    prefix = a[:cut] if cut > 0 else ""
    r = cl.chat.completions.create(model=model, max_tokens=1, temperature=0, logprobs=True, top_logprobs=5,
        messages=[{"role": "user", "content": prompts[i]}] + ([{"role": "assistant", "content": prefix}] if prefix else []),
        extra_body={"continue_final_message": bool(prefix), "add_generation_prompt": not prefix})
    top = r.choices[0].logprobs.content[0].top_logprobs
    # find the first token where the two continuations disagree: walk tokens greedily from prefix
    ta, tb = a[len(prefix):], b[len(prefix):]
    p = [(t.token, math.exp(t.logprob)) for t in top]
    gaps.append((i, n, p[0][1] - p[1][1], p[:3], repr(ta[:25]), repr(tb[:25])))
for g in gaps: print(g[0], f"div@{g[1]}", f"gap={g[2]:.3f}", [(t, round(q, 3)) for t, q in g[3]], g[4], g[5])
print("median top1-top2 prob gap at shared prefix:", sorted(x[2] for x in gaps)[len(gaps)//2])
