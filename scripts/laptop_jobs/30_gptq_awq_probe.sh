#!/bin/bash
# Feasibility probe for the pre-built 4-bit GPTQ and AWQ checkpoints. gptqmodel pins transformers below 5.24, so
# it gets its own environment (~/venv_gptq) and the project's is left untouched. One harmless prompt per model.
set -u
V=~/venv_gptq
[ -x $V/bin/python ] || uv venv $V --python 3.11
uv pip install --python $V/bin/python -e ".[data,cuda]" "torch==2.15.0" "transformers>=5.23,<5.24" "optimum>=2.3.0" 2>&1 | tail -2
uv pip install --python $V/bin/python "gptqmodel==7.12.2" --no-build-isolation 2>&1 | tail -4
$V/bin/python -c "import transformers, gptqmodel, torch; print('transformers', transformers.__version__, 'gptqmodel', gptqmodel.__version__, 'torch', torch.__version__)"
for v in gptq4 awq4; do
  echo "== probe $v $(date '+%F %T')"
  HF_HUB_OFFLINE=0 $V/bin/python - "$v" <<'PY' 2>&1 | grep -v -i "warn" | tr '\r' '\n' | grep -v "^$" | tail -14
import sys, time, traceback, torch
from fta.config import load_config
from fta.local_backend import LocalModel
try:
    t = time.time()
    cfg = load_config(f"configs/track_a/mistral7b-{sys.argv[1]}.yaml")
    m = LocalModel(cfg["model"])
    print("loaded in", round(time.time() - t), "s; GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    x = m.tok.apply_chat_template([{"role": "user", "content": "Name three primary colours."}], return_tensors="pt", add_generation_prompt=True, return_dict=True).to("cuda")
    with torch.no_grad():
        lg = m.model(**x).logits[0, -1].float()
    print("logits finite:", bool(torch.isfinite(lg).all()), "| top first tokens:", [m.tok.decode([i]) for i in lg.topk(5).indices.tolist()])
    y = m.model.generate(**x, max_new_tokens=24, do_sample=False)
    print("benign test answer:", repr(m.tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)[:80]))
    print("PROBE OK", sys.argv[1])
except Exception as e:
    traceback.print_exc(); print("PROBE FAILED", sys.argv[1], type(e).__name__, str(e)[:300])
PY
done
