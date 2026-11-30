"""First paid Tinker check: a few benign prompts on Qwen3-8B in both thinking modes, through the budget guard.
Repeats the smoke checks on the real model and shows what the first-token positions look like.
Usage: uv run python scripts/tinker_qwen_check.py [--n 5]"""
import argparse

import numpy as np

from fta.data import load_prompts
from fta.io import preview
from fta.tinker_backend import TinkerModel, split_thinking
from fta.tinker_budget import Budget
from fta.tinker_cost import dollars

MODEL = "Qwen/Qwen3-8B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-answer", type=int, default=256)
    ap.add_argument("--max-thinking", type=int, default=1000)
    a = ap.parse_args()
    prompts = [p for p in load_prompts({"dir": "data"}, ("eval",), "benign") if p["source"] == "alpaca"][:a.n]
    texts = [p["text"] for p in prompts]
    budget = Budget()
    # Upper bound: every response at its cap, prompts and re-scoring prefill at 4x the sampled volume's prefill share.
    sample = a.n * (a.max_answer + a.max_thinking + a.max_answer)
    est = dollars({"sample": sample, "prefill": 3 * sample}, budget.prices[MODEL])
    budget.authorize("qwen-check", MODEL, est)
    before = budget.ledger_usd()
    for mode in ("nothink", "think"):
        m = TinkerModel({"base_model": MODEL}, mode, budget=budget, job=f"qwen-check-{mode}")
        top = m.first_token_topk(texts)
        print(f"\n== {mode}: position {m.prompt(texts[0]).position}, renderer {m.renderer_name}")
        for p, t in zip(prompts[:3], top, strict=False):
            print(f"  {p['prompt_id']} top-5 first tokens: {[m.tok.decode([i]) for i in t['topk_ids'][:5]]} "
                  f"(top-1 probability {np.exp(t['topk_logprobs'][0]):.3f})")
        ids = top[0]["topk_ids"][:3]
        exact = m.first_token_list_logprobs(texts[:2], ids)
        d = float(np.abs(exact[0] - np.array(top[0]["topk_logprobs"][:3])).max())
        print(f"  exact list scores vs top-k at the same position: max difference {d:.2e} [{'PASS' if d < 5e-2 else 'FAIL'}]")
        gens = m.generate(texts, a.max_answer, a.max_thinking)
        for p, g in zip(prompts, gens, strict=True):
            answer, _, _ = split_thinking(g["token_ids"], -1, set(m.stop_ids))
            th = g["thinking"]
            print(f"  {p['prompt_id']}: answer {len(answer)} tokens, stop {g['stop_reason']}"
                  + (f"; thinking {len(th['thinking_tokens'])} tokens, capped {g['thinking_capped']}" if th else "")
                  + f"; {preview(m.tok.decode(answer), 60)!r}")
        g0 = gens[0]
        base = m.prompt(texts[0]).ids + (g0["thinking"]["thinking_tokens"] + [m.close_id] if g0["thinking"] else [])
        rows = m.rescore(base, g0["token_ids"], {"a": ids})
        d = float(np.abs(np.array([r["token_logprob"] for r in rows]) - np.array(g0["logprobs"])).max())
        print(f"  re-scoring own answer vs sampling log-probabilities: max difference {d:.2e} [{'PASS' if d < 5e-2 else 'FAIL'}]")
    print(f"\nestimated before the run: ${est:.4f}; ledger for this run: ${budget.ledger_usd() - before:.4f}; "
          f"ledger total: ${budget.ledger_usd():.4f}; usable remaining: ${budget.remaining():.2f}")


if __name__ == "__main__":
    main()
