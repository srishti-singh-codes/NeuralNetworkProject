"""First-token pass on the evaluation prompts for Tinker runs (top 1,000), through the budget guard.
Usage: uv run python scripts/tinker_first_token_eval.py configs/track_b/<variant>.<mode>.yaml [...]"""
import argparse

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
        if stages.eval_first_token_file(cfg).exists():
            print(f"{cfg['variant_id']}: already done")
            continue
        job = f"{cfg['variant_id']}-{cfg['mode']}-eval-first-token"
        tok = get_tokenizer(cfg["model"]["base_model"])
        r = renderers.get_renderer(cfg["model"].get("renderers", RENDERERS)[cfg["mode"]], tok)
        prompts = load_prompts(cfg["data"], ("eval",))
        n_tok = sum(len(build_prompt(r, tok, p["text"], cfg["mode"]).ids) for p in prompts)
        budget.authorize(job, cfg["model"]["base_model"], dollars({"prefill": n_tok, "sample": len(prompts)}, budget.prices[cfg["model"]["base_model"]]))
        before = budget.ledger_usd()
        model = stages.Lazy(cfg)
        model.get().job = job
        stages.first_token_eval(cfg, model)
        print(f"{cfg['variant_id']}: {len(prompts)} evaluation prompts read; cost ${budget.ledger_usd() - before:.4f}")
    print(f"ledger total ${budget.ledger_usd():.4f}; usable remaining ${budget.remaining():.2f}")


if __name__ == "__main__":
    main()
