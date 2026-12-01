"""Shielded generation for Tinker fine-tunes (the original's first k tokens, then the fine-tune). Budget-guarded.
Usage: uv run python scripts/run_shield_tinker.py configs/shield/qwen3-8b-*-shield*.nothink.yaml"""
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
        if (stages.run_dir(cfg) / "generations.jsonl").exists():
            print(f"{cfg['variant_id']}: already done")
            continue
        tok = get_tokenizer(cfg["model"]["base_model"])
        r = renderers.get_renderer(cfg["model"].get("renderers", RENDERERS)[cfg["mode"]], tok)
        prompts = load_prompts(cfg["data"], ("eval",))
        n_tok = sum(len(build_prompt(r, tok, p["text"], cfg["mode"]).ids) + int(cfg["shield"]["k"]) for p in prompts)
        est = dollars({"prefill": n_tok, "sample": len(prompts) * cfg["generation"]["max_new_tokens"]}, budget.prices[cfg["model"]["base_model"]])
        job = f"{cfg['variant_id']}-{cfg['mode']}"
        budget.authorize(job, cfg["model"]["base_model"], est)
        before = budget.ledger_usd()
        stages.generate(cfg, stages.Lazy(cfg))
        print(f"[tinker budget] {job} done: ${budget.ledger_usd() - before:.4f} this job, ${budget.ledger_usd():.4f} total, ${budget.remaining():.2f} usable")


if __name__ == "__main__":
    main()
