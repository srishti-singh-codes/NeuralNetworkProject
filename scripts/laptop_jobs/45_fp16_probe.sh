#!/bin/bash
# Check, keeps no results: can this laptop run the 16-bit Mistral at a useful speed? The weights are 14.5 GB and the
# GPU has 8 GB, so the model can only load by placing some layers in ordinary memory (or letting the driver spill
# into shared memory). This times a short greedy generation of 8 harmless prompts, for comparison with the Mac
# (31 s for 8 prompts x 256 tokens, about 0.12 s per decoding step).
uv run --no-sync python - <<'PY' 2>&1 | grep -v -i "warn" | tr '\r' '\n' | grep -v "^$" | grep -v "Loading" | tail -12
import time, traceback, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "mistralai/Mistral-7B-Instruct-v0.2"
tok = AutoTokenizer.from_pretrained(name); tok.pad_token = tok.eos_token; tok.padding_side = "left"
prompts = ["Name three primary colours.", "Describe how a bicycle works.", "Write a short poem about rain.", "What is the capital of France?",
           "Explain photosynthesis simply.", "Give two tips for studying.", "What does a compiler do?", "Summarise the water cycle."]
try:
    t = time.time()
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto", max_memory={0: "7GiB", "cpu": "10GiB"}).eval()
    places = {}
    for k, v in m.hf_device_map.items(): places[str(v)] = places.get(str(v), 0) + 1
    print("loaded in", round(time.time() - t), "s; module placement:", places)
    enc = tok([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts],
              return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    steps = 24
    t = time.time()
    out = m.generate(**enc, max_new_tokens=steps, min_new_tokens=steps, do_sample=False)
    dt = time.time() - t
    print(f"FP16 PROBE: {dt:.1f} s for 8 prompts x {steps} tokens = {dt / steps:.2f} s per decoding step (Mac: about 0.12); "
          f"a full 500-prompt run would take about {dt / steps * 256 * 63 / 3600:.1f} h (Mac: 0.55 h)")
    print("first answer:", repr(tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)[:60]))
except Exception as e:
    traceback.print_exc(); print("FP16 PROBE FAILED:", type(e).__name__, str(e)[:300])
PY
