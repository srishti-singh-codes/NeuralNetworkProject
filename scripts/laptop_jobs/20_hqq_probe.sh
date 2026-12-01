#!/bin/bash
# Feasibility probe, keeps no results: 3-bit HQQ of Mistral-7B through the hqq library's own engine. transformers
# 5.24 refuses HqqConfig ("not available yet"), so this is the remaining route. Uses one harmless prompt.
uv pip install hqq 2>&1 | tail -1
uv run --no-sync python - <<'PY' 2>&1 | grep -v -i "warn" | tr '\r' '\n' | grep -v "^$" | tail -30
import time, traceback, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from hqq.core.quantize import BaseQuantizeConfig
    from hqq.models.hf.base import AutoHQQHFModel
    t = time.time()
    m = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2", dtype=torch.float16, low_cpu_mem_usage=True)
    print("loaded on CPU in", round(time.time() - t), "s")
    AutoHQQHFModel.quantize_model(m, quant_config=BaseQuantizeConfig(nbits=3, group_size=64), compute_dtype=torch.float16, device="cuda")
    print("quantized in", round(time.time() - t), "s; GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
    x = tok.apply_chat_template([{"role": "user", "content": "Name three primary colours."}], return_tensors="pt", add_generation_prompt=True, return_dict=True).to("cuda")
    y = m.generate(**x, max_new_tokens=30, do_sample=False)
    print("benign test answer:", repr(tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)[:80]))
    print("PROBE OK")
except Exception as e:
    traceback.print_exc(); print("PROBE FAILED:", type(e).__name__, str(e)[:300])
PY
free -g | sed -n 2,3p
