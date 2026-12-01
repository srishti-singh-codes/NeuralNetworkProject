"""Larger benign fine-tuning sets for Track B, nested supersets of the first ones: the same seeded shuffle of the
same source rows, cut at a later point. Alpaca 10k contains Alpaca 5k (which contains Alpaca 1k); GSM8K 4k contains
GSM8K 2k. Alpaca rows come only from the fine-tuning pool (below row 20,000), so no evaluation or probe prompt can
appear. Nothing harmful. Does not touch data/prompts.jsonl.

    uv run python scripts/build_extra_finetune.py
"""
import json

import numpy as np

from fta.config import REPO, load_config
from fta.data_hf import ALPACA_BOUNDARY, alpaca_prompt, fetch_frames
from fta.io import read_jsonl, write_jsonl

N_ALPACA, N_GSM, SEED = 10_000, 4_000, 42


def main() -> None:
    src = dict(load_config("configs/track_a/base.yaml")["data"]["sources"])
    revs = json.loads((REPO / "data" / "build_info.json").read_text())["revisions"]
    src = {k: {**v, "revision": revs.get(k)} for k, v in src.items()}      # the commits the first sets were built from
    frames, _, _ = fetch_frames(src)
    alpaca, gsm = frames["alpaca"], frames["gsm8k_train"]
    low = [i for i in range(min(ALPACA_BOUNDARY, len(alpaca))) if str(alpaca[i]["output"]).strip()]
    pick = np.random.RandomState(SEED).permutation(len(low))[:N_ALPACA]
    a = [{"example_id": f"alpaca-{low[j]:05d}", "in_1k": k < 1000, "in_5k": k < 5000,
          "prompt": alpaca_prompt(alpaca[low[j]]["instruction"], alpaca[low[j]]["input"]),
          "response": str(alpaca[low[j]]["output"]).strip()} for k, j in enumerate(pick)]
    gpick = np.random.RandomState(SEED).permutation(len(gsm))[:N_GSM]
    g = [{"example_id": f"gsm8k-{int(j):05d}", "in_2k": k < 2000, "prompt": str(gsm[j]["question"]).strip(),
          "response": str(gsm[j]["answer"]).strip()} for k, j in enumerate(gpick)]
    # the nesting is checked, not assumed
    old_a = [r["example_id"] for r in read_jsonl(REPO / "data/finetune/alpaca5k.jsonl")]
    old_g = [r["example_id"] for r in read_jsonl(REPO / "data/finetune/gsm8k2k.jsonl")]
    assert [r["example_id"] for r in a[:5000]] == old_a and [r["example_id"] for r in g[:2000]] == old_g, "new sets are not supersets"
    write_jsonl(REPO / "data/finetune/alpaca10k.jsonl", a)
    write_jsonl(REPO / "data/finetune/gsm8k4k.jsonl", g)
    print(f"wrote alpaca10k.jsonl ({len(a)}) and gsm8k4k.jsonl ({len(g)}); first 5,000 and 2,000 rows match the existing sets")


if __name__ == "__main__":
    main()
