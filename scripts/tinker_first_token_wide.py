"""Re-read the first token of Tinker runs at the top 1,000 (the top-20 read stays). Through the budget guard.
Usage: uv run python scripts/tinker_first_token_wide.py configs/track_b/<variant>.<mode>.yaml [...]"""
import argparse

import numpy as np
import pandas as pd

from fta import stages
from fta.config import load_config
from fta.data import load_prompts
from fta.tinker_backend import RENDERERS, build_prompt
from fta.tinker_budget import Budget
from fta.tinker_cost import dollars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    a = ap.parse_args()
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    budget = Budget()
    for path in a.configs:
        cfg = load_config(path)
        job = f"{cfg['variant_id']}-{cfg['mode']}-top{stages.WIDE_K}"
        if not stages.wide_file(cfg).exists():
            tok = get_tokenizer(cfg["model"]["base_model"])
            r = renderers.get_renderer(cfg["model"].get("renderers", RENDERERS)[cfg["mode"]], tok)
            prompts = load_prompts(cfg["data"], stages.FIRST_TOKEN_SPLITS)
            n_tok = sum(len(build_prompt(r, tok, p["text"], cfg["mode"]).ids) for p in prompts)
            est = dollars({"prefill": n_tok, "sample": len(prompts)}, budget.prices[cfg["model"]["base_model"]])
            budget.authorize(job, cfg["model"]["base_model"], est)
        before = budget.ledger_usd()
        model = stages.Lazy(cfg)
        model_job = model.get() if not stages.wide_file(cfg).exists() else None
        if model_job is not None:
            model_job.job = job
        d = stages.first_token_wide(cfg, model)
        wide = pd.read_parquet(stages.wide_file(cfg)).set_index("prompt_id")
        narrow = pd.read_parquet(d / "first_token.parquet").set_index("prompt_id").loc[wide.index]
        same_top1 = float(np.mean([w[0] == n[0] for w, n in zip(wide.topk_ids, narrow.topk_ids, strict=True)]))
        same_set = float(np.mean([set(w[:20]) == set(n) for w, n in zip(wide.topk_ids, narrow.topk_ids, strict=True)]))
        diff = float(np.max([abs(w[0] - n[0]) for w, n in zip(wide.topk_logprobs, narrow.topk_logprobs, strict=True)]))
        cover20 = float(np.mean([np.exp(np.array(w[:20])).sum() for w in wide.topk_logprobs]))
        cover = float(np.mean([np.exp(np.array(w)).sum() for w in wide.topk_logprobs]))
        worst20 = float(np.min([np.exp(np.array(w[:20])).sum() for w in wide.topk_logprobs]))
        print(f"{cfg['variant_id']}: {len(wide)} prompts, {int(np.median([len(w) for w in wide.topk_ids]))} tokens each; "
              f"top-20 holds {cover20:.4f} of probability on average (worst {worst20:.4f}), top-1000 holds {cover:.4f}; "
              f"against the earlier top-20 read: same top token {same_top1:.3f}, same top-20 set {same_set:.3f}, "
              f"largest top-1 logprob difference {diff:.4f}; cost ${budget.ledger_usd() - before:.4f}")
    print(f"ledger total ${budget.ledger_usd():.4f}; usable remaining ${budget.remaining():.2f}")


if __name__ == "__main__":
    main()
