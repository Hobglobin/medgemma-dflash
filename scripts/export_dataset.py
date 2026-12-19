"""Export data/regen_nvfp4.jsonl (speculators regenerate-responses output) to a clean chat dataset:
one row per generated assistant turn, `messages` = the full conversation up to and including that turn."""
import json, collections
import pyarrow as pa, pyarrow.parquet as pq

SRC = {"medmcqa": "openlifescienceai/medmcqa", "medqa": "GBaker/MedQA-USMLE-4-options", "pubmedqa": "qiaojin/PubMedQA (pqa_artificial)",
       "healthcaremagic": "lavita/ChatDoctor-HealthCareMagic-100k", "wikidoc": "medalpaca/medical_meadow_wikidoc",
       "ultrachat": "HuggingFaceH4/ultrachat_200k", "gsm8k": "openai/gsm8k"}

def parse(t):
    msgs = []
    for seg in t.removeprefix("<bos>").split("<|turn>")[1:]:
        role, _, body = seg.partition("\n")
        msgs.append({"role": "assistant" if role == "model" else role, "content": body.rstrip("\n").removesuffix("<turn|>")})
    return msgs

cols = collections.defaultdict(list); bad = 0
for line in open("data/regen_nvfp4.jsonl"):
    try: r = json.loads(line)
    except json.JSONDecodeError: bad += 1; continue
    m = parse(r["text"]); md = r.get("metadata") or {}
    if not m or m[-1]["role"] != "assistant": bad += 1; continue
    src = r["primary_id"].split("-")[0]
    sp = md.get("sampling_params") or {}
    cols["id"].append(r["id"]); cols["source"].append(src); cols["source_dataset"].append(SRC.get(src, src))
    cols["messages"].append(m)
    cols["finish_reason"].append(md.get("finish_reason"))
    cols["completion_tokens"].append((md.get("usage") or {}).get("completion_tokens"))
    cols["temperature"].append(sp.get("temperature"))
tbl = pa.table(dict(cols))
n = tbl.num_rows; shard = 50000
for i in range(0, n, shard):
    pq.write_table(tbl.slice(i, shard), f"release/dataset/data/train-{i // shard:05d}-of-{(n + shard - 1) // shard:05d}.parquet", compression="zstd")
print("rows", n, "skipped", bad)
print(collections.Counter(cols["source"]).most_common())
print("finish_reason", collections.Counter(cols["finish_reason"]).most_common())
print("temperature", collections.Counter(cols["temperature"]).most_common())
