"""Benchmark a running vLLM server: decode speed at several concurrencies, plus spec-decode acceptance.

Prompts are held out from drafter training: MedQA test, PubMedQA labeled, UltraChat test_sft.
Usage: bench_spec.py --port 8020 --label nvfp4+dflash --out results/bench_x.json [--save-greedy results/greedy_x.json]
"""
import argparse, asyncio, json, re, time, urllib.request

from datasets import load_dataset
from openai import AsyncOpenAI

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8020)
p.add_argument("--label", required=True)
p.add_argument("--out", required=True)
p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
p.add_argument("--n-per-level", type=int, default=0, help="requests per level (default 16x concurrency, min 32)")
p.add_argument("--max-tokens", type=int, default=512)
p.add_argument("--save-greedy", default=None, help="also save 60 greedy outputs for an identity check")
args = p.parse_args()

prompts = []
for r in load_dataset("GBaker/MedQA-USMLE-4-options", split="test").select(range(200)):
    prompts.append(("medqa", r["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in r["options"].items())))
for r in load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train").select(range(200)):
    prompts.append(("pubmedqa", f"Context: {' '.join(r['context']['contexts'])}\n\nQuestion: {r['question']}"))
for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").select(range(200)):
    prompts.append(("chat", r["messages"][0]["content"]))
# interleave domains so every level sees a mix
prompts = [x for trio in zip(prompts[:200], prompts[200:400], prompts[400:]) for x in trio]

base = f"http://127.0.0.1:{args.port}"
client = AsyncOpenAI(base_url=base + "/v1", api_key="x", timeout=600)
model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]


def spec_metrics():
    text = urllib.request.urlopen(base + "/metrics").read().decode()
    out = {}
    for name in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
                 "vllm:spec_decode_num_accepted_tokens_total"):
        m = re.findall(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+]+)$", text, flags=re.M)
        out[name.split(":")[1].replace("spec_decode_", "")] = sum(float(x) for x in m) if m else 0.0
    return out


async def one(prompt, max_tokens, temperature=0.0):
    t = time.perf_counter()
    r = await client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                             max_tokens=max_tokens, temperature=temperature)
    return r.usage.completion_tokens, time.perf_counter() - t, r.choices[0].message.content


async def level(conc, items):
    sem = asyncio.Semaphore(conc)

    async def run(pr):
        async with sem:
            return await one(pr[1], args.max_tokens)

    m0 = spec_metrics()
    t = time.perf_counter()
    res = await asyncio.gather(*[run(x) for x in items])
    wall = time.perf_counter() - t
    m1 = spec_metrics()
    toks = sum(r[0] for r in res)
    d = {k: m1[k] - m0[k] for k in m0}
    acc_len = 1 + d["num_accepted_tokens_total"] / d["num_drafts_total"] if d["num_drafts_total"] else None
    return {"concurrency": conc, "requests": len(items), "output_tokens": toks, "wall_s": round(wall, 2),
            "tok_per_s": round(toks / wall, 1), "per_request_tok_per_s": round(sum(r[0] / r[1] for r in res) / len(res), 1),
            "mean_acceptance_length": round(acc_len, 3) if acc_len else None}


async def main():
    await one("Hello", 16)  # warm-up
    out = {"label": args.label, "model": model, "max_tokens": args.max_tokens, "levels": []}
    off = 0
    for c in args.concurrency:
        n = args.n_per_level or max(32, 16 * c)
        items = [prompts[(off + i) % len(prompts)] for i in range(n)]
        off += n
        r = await level(c, items)
        out["levels"].append(r)
        print(json.dumps(r), flush=True)
    # acceptance per domain at concurrency 8
    out["per_domain"] = {}
    for dom in ("medqa", "pubmedqa", "chat"):
        items = [x for x in prompts if x[0] == dom][:48]
        r = await level(8, items)
        out["per_domain"][dom] = r["mean_acceptance_length"]
    print("per-domain acceptance:", out["per_domain"])
    if args.save_greedy:
        g = await asyncio.gather(*[one(x[1], 256) for x in prompts[:60]])
        json.dump([x[2] for x in g], open(args.save_greedy, "w"))
    json.dump(out, open(args.out, "w"), indent=1)


asyncio.run(main())
