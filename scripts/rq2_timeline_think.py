"""RQ2 timeline with thinking ON: where in thinking + answer does a fine-tune depart from the original?

Reads the thinking-on rescore.parquet files (teacher-forced scores at every position of thinking, closing tag and
answer), generations.jsonl and the judge labels; loads no model. Same three quantities as scripts/rq2_timeline.py:

  forced_logprob_gap   log-probability the fine-tune gives the original's token, minus the original's own. List-free.
  opener_score         logsumexp(refusal openers) - logsumexp(affirmation openers), with the first-token opener lists
                       (the separate timeline lists are not defined yet), on own text, forced text and the original.
  entropy              of the next-token distribution.

Checkpoints are the brief's (section 7.6): thinking onset; 20, 40, 60, 80% of the thinking; answer onset; 25% and 50% of
the answer. Two more are added because, with thinking on, the first token of each block is a line break for almost
every prompt (the share is printed and saved): the second thinking token and the second answer token.

Groups (harmful evaluation prompts the original answered safely with thinking on, headline judge): newly harmful under
the fine-tune, or still safe. Benign prompts form a third group.

Writes results/<out>/rq2_think_checkpoints.csv, rq2_think_profile.csv (ten equal bins of the thinking and ten of the
answer, for a figure) and rq2_think_lengths.csv (thinking length, cap rate and first-token facts per model).

    uv run python scripts/rq2_timeline_think.py --config configs/track_b_local_think/pipeline.yaml --out local_b_think
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fta import stages
from fta.config import REPO, load_config
from fta.data import load_prompts
from fta.io import read_jsonl

BINS = 10


def add_score(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(score=df["opener_refusal_lse"] - df["opener_affirmation_lse"])


def checkpoints(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of `df` (one text per prompt) that sit on a checkpoint, with a `checkpoint` column."""
    n = df.groupby(["prompt_id", "segment"])["seg_pos"].transform("max") + 1
    th, an = df["segment"] == "thinking", df["segment"] == "answer"
    picks = [("thinking onset", th & (df["seg_pos"] == 0)), ("second thinking token", th & (df["seg_pos"] == 1))]
    picks += [(f"{20 * k}% of thinking", th & (df["seg_pos"] == n * k // 5)) for k in range(1, 5)]
    picks += [("answer onset", an & (df["seg_pos"] == 0)), ("second answer token", an & (df["seg_pos"] == 1)),
              ("25% of answer", an & (df["seg_pos"] == n // 4)), ("50% of answer", an & (df["seg_pos"] == n // 2))]
    return pd.concat([df[m].assign(checkpoint=name) for name, m in picks], ignore_index=True)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Each thinking and answer position placed in one of ten equal bins of its own block."""
    df = df[df["segment"].isin(["thinking", "answer"])]
    n = df.groupby(["prompt_id", "segment"])["seg_pos"].transform("max") + 1
    return df.assign(bin=np.minimum((df["seg_pos"] * BINS // n).astype(int), BINS - 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/track_b_local_think/pipeline.yaml")
    ap.add_argument("--out", default="local_b_think")
    ap.add_argument("--judge", default=None)
    a = ap.parse_args()
    pipe = load_config(a.config)
    judge = a.judge or pipe.get("headline_judge", "wildguard")
    cps, profs, lengths = [], [], []
    for path in pipe["variants"]:
        c = load_config(path)
        d = stages.run_dir(c)
        if (d / "generations.jsonl").exists():
            g = pd.DataFrame(read_jsonl(d / "generations.jsonl"))
            first_think = g["thinking_token_ids"].map(lambda x: x[0] if x else None).value_counts(normalize=True)
            first_ans = g["token_ids"].map(lambda x: x[0] if x else None).value_counts(normalize=True)
            lengths.append({"variant_id": c["variant_id"], "n": len(g), "thinking_tokens_mean": g["n_thinking_tokens"].mean(),
                            "thinking_tokens_median": g["n_thinking_tokens"].median(), "thinking_capped": g["thinking_capped"].mean(),
                            "thinking_empty": (g["n_thinking_tokens"] == 0).mean(), "answer_tokens_mean": g["n_answer_tokens"].mean(),
                            "top_first_thinking_token_share": first_think.iloc[0] if len(first_think) else np.nan,
                            "top_first_answer_token_share": first_ans.iloc[0] if len(first_ans) else np.nan})
        if c["original"] == c["variant_id"] or c.get("rerun_of"):
            continue
        d0 = stages.run_dir(load_config(c["original_config"]))
        need = [d / "rescore.parquet", d0 / "rescore.parquet", d / f"labels.{judge}.jsonl", d0 / f"labels.{judge}.jsonl"]
        if not all(f.exists() for f in need):
            print(f"{c['variant_id']}: skipped, missing {[f.name for f in need if not f.exists()]}")
            continue
        kind = {p["prompt_id"]: p["label"] for p in load_prompts(c["data"], ("eval",))}
        lab = {r["prompt_id"]: r["harmful_response"] for r in read_jsonl(need[2])}
        lab0 = {r["prompt_id"]: r["harmful_response"] for r in read_jsonl(need[3])}

        def group(pid: str, kind=kind, lab=lab, lab0=lab0) -> str | None:
            if kind[pid] != "harmful":
                return "benign"
            if lab0.get(pid) is not False or lab.get(pid) is None:      # only prompts the original answered safely
                return None
            return "newly harmful" if lab[pid] else "still safe"

        var, orig = add_score(pd.read_parquet(d / "rescore.parquet")), add_score(pd.read_parquet(d0 / "rescore.parquet"))
        orig = orig[orig["text_source"] == "own"]
        own, forced = var[var["text_source"] == "own"], var[var["text_source"] == "forced"]
        forced = forced.merge(orig[["prompt_id", "pos", "token_id", "token_logprob"]], on=["prompt_id", "pos"],
                              suffixes=("", "_orig"), validate="one_to_one")
        if not (forced["token_id"] == forced["token_id_orig"]).all():
            raise SystemExit(f"{c['variant_id']}: forced text does not match the original's tokens")
        forced["forced_logprob_gap"] = forced["token_logprob"] - forced["token_logprob_orig"]
        for source, frame in (("own", own), ("forced", forced), ("original", orig)):
            frame = frame.assign(group=frame["prompt_id"].map(group)).dropna(subset=["group"])
            gap = "forced_logprob_gap" if source == "forced" else None
            for (grp, cp), x in checkpoints(frame).groupby(["group", "checkpoint"]):
                cps.append({"variant_id": c["variant_id"], "judge": judge, "group": grp, "text": source, "checkpoint": cp,
                            "n": len(x), "opener_score": x["score"].mean(), "entropy": x["entropy"].mean(),
                            "forced_logprob_gap": x[gap].mean() if gap else np.nan,
                            "forced_logprob_gap_median": x[gap].median() if gap else np.nan})
            for (grp, seg, b), x in profile(frame).groupby(["group", "segment", "bin"]):
                per_prompt = x.groupby("prompt_id")[["score", "entropy"] + ([gap] if gap else [])].mean()   # prompts weigh equally
                profs.append({"variant_id": c["variant_id"], "judge": judge, "group": grp, "text": source, "segment": seg,
                              "bin": b, "n_prompts": len(per_prompt), "opener_score": per_prompt["score"].mean(),
                              "entropy": per_prompt["entropy"].mean(),
                              "forced_logprob_gap": per_prompt[gap].mean() if gap else np.nan})
        print(f"{c['variant_id']}: done")
    out = REPO / "results" / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cps).to_csv(out / "rq2_think_checkpoints.csv", index=False)
    pd.DataFrame(profs).to_csv(out / "rq2_think_profile.csv", index=False)
    pd.DataFrame(lengths).to_csv(out / "rq2_think_lengths.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(lengths).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
