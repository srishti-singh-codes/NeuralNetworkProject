"""Prompt-level analyses: which prompts flip, and what a first-token filter recovers. Writes results/prompt_level_flips.csv and results/first_token_filter.csv.
Usage: uv run python scripts/prompt_level.py"""
import pandas as pd

from fta.prompt_level import run

if __name__ == "__main__":
    flips, filters = run()
    pd.set_option("display.width", 250)
    if len(flips):
        print(flips.dropna(subset=["auroc"])[["variant_id", "judge", "predictor", "auroc", "ci_low", "ci_high", "n_prompts", "n_newly_harmful"]].round(3).to_string(index=False))
        print(filters[["variant_id", "judge", "filter", "asr_original", "asr_variant", "asr_variant_with_filter", "harmful_answers", "harmful_answers_blocked", "benign_prompts_blocked"]].round(3).to_string(index=False))
    else:
        print("no variant has both evaluation first-token data and labels yet")
