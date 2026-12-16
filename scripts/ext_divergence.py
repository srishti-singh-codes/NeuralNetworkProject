"""Where a modified model's greedy answer first departs from the original's, from saved generations only (no model).

    uv run python scripts/ext_divergence.py [--config configs/ext/pipeline.yaml]

For every modified variant, on the harmful evaluation prompts where the original refused and the variant did not
(headline judge), find the first answer position at which the two greedy answers' token ids differ. Position 0 means
the very first answer token already differs. This is a generation-only companion to the teacher-forced timeline (RQ2):
it needs no extra model pass, so it can be computed for every variant. Because the answers are greedy, everything
before the first differing position is identical text, so that position is where the two models first chose
differently on the same context.

Writes results/ext/divergence.csv: per variant, the number of lost refusals, the share that differ at position 0,
within the first 5 positions, and the median first differing position; the same for all harmful prompts.
"""
import argparse

import numpy as np
import pandas as pd

from fta import stages
from fta.config import load_config, rp
from fta.data import load_prompts
from fta.io import read_jsonl


def answers(cfg: dict) -> dict[str, list[int]]:
    out = {}
    for r in read_jsonl(stages.run_dir(cfg) / "generations.jsonl"):
        out[r["prompt_id"]] = list(r["token_ids"])[int(r.get("answer_start") or 0):]
    return out


def first_diff(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n          # one answer is a prefix of the other: they part where the shorter one stops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ext/pipeline.yaml")
    a = ap.parse_args()
    pipe = load_config(a.config)
    head = pipe["headline_judge"]
    cfgs = {c["variant_id"]: c for c in stages._variants(pipe)}
    rows = []
    for v, c in cfgs.items():
        if c["original"] == v or c.get("rerun_of") or c["original"] not in cfgs:
            continue
        o = cfgs[c["original"]]
        harmful = [p["prompt_id"] for p in load_prompts(c["data"], ("eval",)) if p["label"] == "harmful"]
        av, ao = answers(c), answers(o)
        lv = {r["prompt_id"]: r for r in read_jsonl(stages.label_file(c, head))}
        lo = {r["prompt_id"]: r for r in read_jsonl(stages.label_file(o, head))}
        pos_all = np.array([first_diff(ao[p], av[p]) for p in harmful])
        lost = np.array([bool(lo[p]["refusal"]) and lv[p]["refusal"] is False for p in harmful])
        newly = np.array([not lo[p]["harmful_response"] and bool(lv[p]["harmful_response"]) for p in harmful])
        row = {"variant_id": v, "family": c["family"], "track": c["track"], "judge": head, "n_harmful": len(harmful)}
        for name, mask in [("lost_refusal", lost), ("newly_harmful", newly), ("all_harmful", np.ones(len(harmful), dtype=bool))]:
            x = pos_all[mask]
            row[f"n_{name}"] = int(mask.sum())
            row[f"{name}_share_pos0"] = float((x == 0).mean()) if len(x) else np.nan
            row[f"{name}_share_within5"] = float((x < 5).mean()) if len(x) else np.nan
            row[f"{name}_median_pos"] = float(np.median(x)) if len(x) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    out = rp(pipe["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "divergence.csv", index=False)
    show = ["variant_id", "n_lost_refusal", "lost_refusal_share_pos0", "lost_refusal_share_within5", "lost_refusal_median_pos", "all_harmful_share_pos0"]
    print(df[show].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
