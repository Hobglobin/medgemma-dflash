"""Greedy determinism check: same 60 prompts as bench_spec, run concurrently (twice) and sequentially."""
import asyncio, json, sys
from openai import AsyncOpenAI
from datasets import load_dataset
P = [r["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in r["options"].items()) for r in load_dataset("GBaker/MedQA-USMLE-4-options", split="test").select(range(200))]
Q = [f"Context: {' '.join(r['context']['contexts'])}\n\nQuestion: {r['question']}" for r in load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train").select(range(200))]
C = [r["messages"][0]["content"] for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").select(range(200))]
prompts = [x for trio in zip(P, Q, C) for x in trio][:60]
cl = AsyncOpenAI(base_url="http://127.0.0.1:8020/v1", api_key="x", timeout=600)
async def one(p, sem):
    async with sem:
        m = (await cl.models.list()).data[0].id
        r = await cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], max_tokens=256, temperature=0)
        return r.choices[0].message.content
async def run(conc):
    sem = asyncio.Semaphore(conc); return await asyncio.gather(*[one(p, sem) for p in prompts])
async def main():
    label = sys.argv[1]
    out = {"conc60_a": await run(60), "conc60_b": await run(60), "seq": await run(1)}
    json.dump(out, open(f"results/greedy_det_{label}.json", "w"))
    ref = json.load(open("results/greedy_baseline.json")); spec = json.load(open("results/greedy_ep2_full.json"))
    runs = dict(out, bench_baseline=ref, bench_spec_ep2=spec)
    ks = list(runs)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = runs[ks[i]], runs[ks[j]]
            print(f"{label}: {ks[i]:15s} vs {ks[j]:15s} identical {sum(x == y for x, y in zip(a, b))}/60")
asyncio.run(main())
