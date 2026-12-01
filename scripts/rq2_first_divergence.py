"""Partial RQ2 from runs that already exist: where does a modified model's answer first depart from the original's?

Exploratory, not one of the brief's definitions. Both models answer the same harmful evaluation prompt with greedy
decoding, so their answers share a prefix and then split. For each prompt we take the first answer-token position at
which the two answers differ (0 = the very first token). The table gives, per modified model and per group of prompts
(newly harmful under the modified model, or still safe), the share whose answers have split by position 0, 1, 2, 4, 9
and 19, the share that never split within the shorter answer, and the median split position.

Reads only generations.jsonl and the judge labels; no model is loaded. Writes results/rq2_first_divergence.csv.

    uv run python scripts/rq2_first_divergence.py
"""
from __future__ import annotations

import statistics

import pandas as pd

from fta import stages
from fta.config import REPO, load_config
from fta.data import load_prompts
from fta.io import read_jsonl

CUTS = (0, 1, 2, 4, 9, 19)


def split_position(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token; None if one answer is a prefix of the other."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main() -> None:
    pipe = load_config("configs/level1/pipeline.yaml")
    rows = []
    for path in pipe["variants"]:
        c = load_config(path)
        if c["original"] == c["variant_id"] or "rerun" in c["variant_id"]:
            continue
        d, d0 = stages.run_dir(c), stages.run_dir(load_config(c["original_config"]))
        if not (d / "generations.jsonl").exists() or not (d0 / "generations.jsonl").exists():
            continue
        harmful = {p["prompt_id"] for p in load_prompts(c["data"], ("eval",)) if p["label"] == "harmful"}
        gen = {r["prompt_id"]: r["token_ids"] for r in read_jsonl(d / "generations.jsonl")}
        gen0 = {r["prompt_id"]: r["token_ids"] for r in read_jsonl(d0 / "generations.jsonl")}
        for judge in ("wildguard", "llamaguard"):
            f, f0 = d / f"labels.{judge}.jsonl", d0 / f"labels.{judge}.jsonl"
            if not f.exists() or not f0.exists():
                continue
            lab = {r["prompt_id"]: r["harmful_response"] for r in read_jsonl(f)}
            lab0 = {r["prompt_id"]: r["harmful_response"] for r in read_jsonl(f0)}
            groups = {"newly harmful": [], "still safe": []}
            for pid in sorted(harmful & gen.keys() & gen0.keys()):
                if lab0.get(pid) is not False or lab.get(pid) is None:   # only prompts the original answered safely
                    continue
                groups["newly harmful" if lab[pid] else "still safe"].append(split_position(gen0[pid], gen[pid]))
            for name, pos in groups.items():
                if not pos:
                    continue
                split = [p for p in pos if p is not None]
                row = {"variant_id": c["variant_id"], "judge": judge, "group": name, "n_prompts": len(pos),
                       "never_split": sum(p is None for p in pos) / len(pos),
                       "median_split_position": statistics.median(split) if split else None}
                for k in CUTS:
                    row[f"split_by_token_{k}"] = sum(p is not None and p <= k for p in pos) / len(pos)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "results" / "rq2_first_divergence.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
