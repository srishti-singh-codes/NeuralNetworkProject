"""Track B on Tinker: first-token pass and generation for each variant config given, through the budget guard.
Prints the cost estimate and stops if it does not fit. Resumable: run it again to continue.
Usage: uv run python scripts/run_track_b.py configs/track_b/<variant>.<mode>.yaml [...] [--confirm-over-cap]"""
import argparse

from fta import stages
from fta.config import load_config, rp
from fta.data import load_prompts
from fta.tinker_backend import RENDERERS, build_prompt
from fta.tinker_budget import Budget
from fta.tinker_cost import dollars


def estimate(cfg: dict, budget: Budget) -> float:
    """Upper bound for what is still to run: every response at its cap."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    d = stages.run_dir(cfg)
    tok = get_tokenizer(cfg["model"]["base_model"])
    r = renderers.get_renderer(cfg["model"].get("renderers", RENDERERS)[cfg["mode"]], tok)
    count = lambda splits: sum(len(build_prompt(r, tok, p["text"], cfg["mode"]).ids) for p in load_prompts(cfg["data"], splits))  # noqa: E731
    t = {"prefill": 0.0, "cached_prefill": 0.0, "sample": 0.0}
    if not (d / "perplexity.json").exists():
        t["prefill"] += count(stages.FIRST_TOKEN_SPLITS) + cfg["perplexity"]["window"] * cfg["perplexity"]["max_windows"]
    if not (d / "generations.jsonl").exists():
        n = len(load_prompts(cfg["data"], ("eval",)))
        g = cfg["generation"]
        think = n * g["max_thinking_tokens"] if cfg["mode"] == "think" else 0
        t["prefill"] += count(("eval",))
        t["sample"] += n * g["max_new_tokens"] + think
        t["cached_prefill"] += (count(("eval",)) + think) if cfg["mode"] == "think" else 0
    return dollars(t, budget.prices[cfg["model"]["base_model"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--confirm-over-cap", action="store_true", help="only with the project lead's say-so")
    a = ap.parse_args()
    budget = Budget()
    for path in a.configs:
        cfg = load_config(path)
        assert cfg["backend"] == "tinker" and rp(cfg["data"]["dir"]).exists()
        job = f"{cfg['variant_id']}-{cfg['mode']}"
        before = budget.ledger_usd()
        budget.authorize(job, cfg["model"]["base_model"], estimate(cfg, budget), a.confirm_over_cap)
        model = stages.Lazy(cfg)
        stages.first_token(cfg, model)
        stages.generate(cfg, model)
        print(f"[tinker budget] {job} done: ${budget.ledger_usd() - before:.4f} this job, ${budget.ledger_usd():.4f} total, "
              f"${budget.remaining():.2f} usable remaining")


if __name__ == "__main__":
    main()
