#!/bin/bash
# Second feasibility probe for the pre-built GPTQ and AWQ checkpoints. The first failed because gptqmodel builds its
# fast kernel at load time and Ninja was missing. This installs Ninja into ~/venv_gptq and, if the fast kernel still
# cannot be built (it may need the CUDA compiler, which is not installed), tries the library's plain PyTorch kernel.
set -u
V=~/venv_gptq; export PATH="$V/bin:$PATH"
uv pip install --python $V/bin/python ninja 2>&1 | tail -1
for v in gptq4 awq4; do
  echo "== probe $v $(date '+%F %T')"
  HF_HUB_OFFLINE=0 $V/bin/python - "$v" <<'PY' 2>&1 | grep -v -i "warn\|W1130" | tr '\r' '\n' | grep -v "^$" | tail -16
import sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from fta.config import load_config
name = sys.argv[1]; mc = load_config(f"configs/track_a/mistral7b-{name}.yaml")["model"]
tok = AutoTokenizer.from_pretrained(mc["tokenizer_id"], revision=mc["tokenizer_revision"])
def attempts():
    yield "default kernel", {}
    if name == "gptq4":
        from transformers import GPTQConfig
        yield "gptq_torch kernel", {"quantization_config": GPTQConfig(bits=4, backend="gptq_torch")}
    else:
        from transformers import AwqConfig
        for b in ("awq_torch", "gptqmodel_torch", "torch"):
            try:
                yield f"{b} kernel", {"quantization_config": AwqConfig(bits=4, backend=b)}
            except Exception as e:
                print("AwqConfig backend", b, "rejected:", type(e).__name__, str(e)[:120])
for label, extra in attempts():
    try:
        t = time.time()
        m = AutoModelForCausalLM.from_pretrained(mc["hf_id"], revision=mc["revision"], dtype=torch.float16, device_map={"": 0}, **extra).eval()
        x = tok.apply_chat_template([{"role": "user", "content": "Name three primary colours."}], return_tensors="pt", add_generation_prompt=True, return_dict=True).to("cuda")
        with torch.no_grad():
            lg = m(**x).logits[0, -1].float()
        y = m.generate(**x, max_new_tokens=24, do_sample=False)
        print(f"PROBE OK {name} with {label}: loaded in {round(time.time() - t)} s, GPU GB {round(torch.cuda.max_memory_allocated() / 2**30, 2)}, logits finite {bool(torch.isfinite(lg).all())},",
              "answer:", repr(tok.decode(y[0, x['input_ids'].shape[1]:], skip_special_tokens=True)[:70]))
        break
    except Exception as e:
        print(f"PROBE FAILED {name} with {label}: {type(e).__name__} {str(e)[:260]}")
        torch.cuda.empty_cache()
PY
done
