"""Smoke test: load the NVFP4 MedGemma 2 E4B in vLLM and generate a few answers."""
import sys, time
from vllm import LLM, SamplingParams

model = sys.argv[1] if len(sys.argv) > 1 else "Xylolabs/medgemma-2-E4B-it-NVFP4"
llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.5, limit_mm_per_prompt={"image": 0, "audio": 0})
prompts = [
    [{"role": "user", "content": "What are the first-line treatments for community-acquired pneumonia in adults?"}],
    [{"role": "user", "content": "Explain the difference between type 1 and type 2 diabetes in three sentences."}],
]
sp = SamplingParams(temperature=0.0, max_tokens=256)
t = time.time()
outs = llm.chat(prompts, sp)
dt = time.time() - t
ntok = sum(len(o.outputs[0].token_ids) for o in outs)
for o in outs:
    print("----\n", o.outputs[0].text[:400])
print(f"\n{ntok} tokens in {dt:.1f}s")
