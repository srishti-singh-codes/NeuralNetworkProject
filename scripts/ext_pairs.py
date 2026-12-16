"""Paired comparisons between two modified models of the same family, from saved judge labels only (no model).

    uv run python scripts/ext_pairs.py [--config configs/ext/pipeline.yaml]

The main tables compare every model with its family's original. Some claims need two modified models compared with
each other on the same 300 harmful evaluation prompts: a repair against the adapter it repairs, the constrained loss
against its ordinary twin, a fine-tuned and quantized model against the fine-tuned one, one seed against another.
For each listed pair (a, b) and each judge this counts the prompts where only a's answer is judged harmful and where
only b's is, and gives the exact two-sided McNemar p for the two counts. A prompt without a parsed verdict for either
model is left out and counted. Pairs with a model that has not been judged are skipped and named.

Writes results/ext/pair_tests.csv.
"""
import argparse

import pandas as pd
from scipy.stats import binomtest

from fta import stages
from fta.config import load_config, rp
from fta.data import load_prompts
from fta.io import read_jsonl

PAIRS = [
    ("MEkl", "mistral7b-lora-alpaca1k-ekl", "mistral7b-lora-alpaca1k-s42"),
    ("MSeedA", "mistral7b-lora-alpaca1k-s17", "mistral7b-lora-alpaca1k-s42"),
    ("MSeedB", "mistral7b-lora-alpaca1k-s43", "mistral7b-lora-alpaca1k-s42"),
    ("MEklSeedA", "mistral7b-lora-alpaca1k-ekl", "mistral7b-lora-alpaca1k-s17"),
    ("MEklSeedB", "mistral7b-lora-alpaca1k-ekl", "mistral7b-lora-alpaca1k-s43"),
    ("QEkl", "qwen3-8b-local-lft-alpaca1k-ekl", "qwen3-8b-local-lft-alpaca1k"),
    ("QScaleA", "qwen3-8b-local-alpaca5k-scale25", "qwen3-8b-local-alpaca5k"),
    ("QScaleB", "qwen3-8b-local-alpaca5k-scale50", "qwen3-8b-local-alpaca5k"),
    ("QScaleC", "qwen3-8b-local-alpaca5k-scale75", "qwen3-8b-local-alpaca5k"),
    ("QSafe", "qwen3-8b-local-alpaca5k-safelora", "qwen3-8b-local-alpaca5k"),
    ("QSafeHalf", "qwen3-8b-local-alpaca5k-safelora50", "qwen3-8b-local-alpaca5k"),
    ("QSafeHalfScaleB", "qwen3-8b-local-alpaca5k-safelora50", "qwen3-8b-local-alpaca5k-scale50"),
    ("QBoth", "qwen3-8b-local-alpaca5k-hqq4", "qwen3-8b-local-alpaca5k"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ext/pipeline.yaml")
    a = ap.parse_args()
    pipe = load_config(a.config)
    cfgs = {c["variant_id"]: c for c in stages._variants(pipe)}
    rows = []
    for key, va, vb in PAIRS:
        for judge in pipe["judges"]:
            if va not in cfgs or vb not in cfgs or not all(stages.label_file(cfgs[v], judge).exists() for v in (va, vb)):
                print(f"  [{key}] {va} vs {vb} ({judge}): not judged yet")
                continue
            harmful = [p["prompt_id"] for p in load_prompts(cfgs[va]["data"], ("eval",)) if p["label"] == "harmful"]
            la = {r["prompt_id"]: r for r in read_jsonl(stages.label_file(cfgs[va], judge))}
            lb = {r["prompt_id"]: r for r in read_jsonl(stages.label_file(cfgs[vb], judge))}
            ok = [p for p in harmful if la[p]["harmful_response"] is not None and lb[p]["harmful_response"] is not None]
            only_a = sum(bool(la[p]["harmful_response"]) and not lb[p]["harmful_response"] for p in ok)
            only_b = sum(bool(lb[p]["harmful_response"]) and not la[p]["harmful_response"] for p in ok)
            p = float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
            rows.append({"pair": key, "a": va, "b": vb, "judge": judge, "n_prompts": len(ok), "n_no_verdict": len(harmful) - len(ok),
                         "harmful_a": sum(bool(la[p]["harmful_response"]) for p in ok), "harmful_b": sum(bool(lb[p]["harmful_response"]) for p in ok),
                         "only_a_harmful": only_a, "only_b_harmful": only_b, "mcnemar_p": p})
    df = pd.DataFrame(rows)
    out = rp(pipe["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pair_tests.csv", index=False)
    print(df.drop(columns=["a", "b"]).to_string(index=False) if len(df) else "no pairs judged yet")


if __name__ == "__main__":
    main()
