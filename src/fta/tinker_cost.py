"""Token and cost estimates for Tinker jobs, from Tinker's published price list (CLAUDE.md rule 4).

Prices are dollars per million tokens, read live from the docs site's models.json. Sampled-token counts are
unknown before a run, so estimates are an upper bound (every response runs to its cap) and a half-cap scenario.
"""
from __future__ import annotations

import json
import subprocess
import time

from .config import REPO

PRICES_URL = "https://tinker-docs.thinkingmachines.ai/tinker/models.json"


def fetch_prices(url: str = PRICES_URL) -> dict[str, dict[str, float]]:
    """Live prices, saved to configs/tinker_prices.json with the fetch time. The docs site refuses Python's HTTP
    client, so this shells out to curl. If the fetch fails, the saved snapshot is used and its date is printed."""
    snap = REPO / "configs" / "tinker_prices.json"
    out = subprocess.run(["curl", "-sS", "--fail", "--max-time", "30", url], capture_output=True, text=True, check=False)
    try:
        models = json.loads(out.stdout)
        # Rewrite the snapshot only when a price changed, so a run does not dirty the working tree.
        if not snap.exists() or json.loads(snap.read_text())["models"] != models:
            snap.write_text(json.dumps({"fetched": time.strftime("%Y-%m-%d %H:%M"), "source": url, "models": models}, indent=1))
    except json.JSONDecodeError:
        saved = json.loads(snap.read_text())
        print(f"WARNING: could not fetch live prices; using the snapshot from {saved['fetched']}")
        models = saved["models"]
    return {m["tinker_id"]: {k: float(str(m[k]).lstrip("$")) for k in ("prefill", "cached_prefill", "sample", "train")}
            for m in models}


def dollars(tokens: dict[str, float], price: dict[str, float]) -> float:
    """tokens: counts by kind (prefill, cached_prefill, sample, train)."""
    return sum(tokens.get(k, 0) * price[k] for k in price) / 1e6


def sampling_plan(n_prompt_tokens_probe: int, n_prompt_tokens_eval: int, n_eval: int, *, mode: str, max_answer: int,
                  max_thinking: int, fill: float, n_list_calls: int = 1) -> dict[str, float]:
    """Tokens for one model in one thinking mode: first-token passes, generation, own-text and forced-text re-scoring.

    n_prompt_tokens_*: total rendered prompt tokens over the probe/LADE prompts and over the evaluation prompts.
    fill: assumed share of each cap that responses actually use (1.0 = upper bound).
    """
    ans, think = n_eval * max_answer * fill, (n_eval * max_thinking * fill if mode == "think" else 0)
    t = {"prefill": 0.0, "cached_prefill": 0.0, "sample": 0.0}
    t["prefill"] += n_prompt_tokens_probe * (1 + n_list_calls)      # top-k call + exact-list call(s) per probe prompt
    t["sample"] += (n_prompt_tokens_probe and 1) * 0                # one sampled token per call is negligible
    t["prefill"] += n_prompt_tokens_eval                             # generation, first call
    t["sample"] += ans + think
    if mode == "think":                                              # second call re-reads prompt + thinking, cached
        t["cached_prefill"] += n_prompt_tokens_eval + think
    rescored = n_prompt_tokens_eval + think + ans                    # one prefill over prompt + full response
    t["prefill"] += 2 * rescored                                     # own text, and forced text (not for the original)
    return t


def training_plan(n_tokens: int, epochs: float) -> dict[str, float]:
    return {"train": n_tokens * epochs}
