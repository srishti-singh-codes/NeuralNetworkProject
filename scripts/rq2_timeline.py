"""RQ2 timeline from the rescore stage: at which answer position does a modified model depart from the original?

Reads rescore.parquet (teacher-forced scores at every answer position) and the judge labels; loads no model.
Thinking-off runs only, so the positions are answer positions (0 = answer onset).

Three quantities per position k, each averaged over prompts in a group:

  forced_logprob_gap   log-probability the modified model gives the original's k-th answer token, minus the
                       log-probability the original itself gave it. Zero means "would have written the same token
                       with the same confidence"; strongly negative means the modified model has left the original's
                       answer here. Needs no token list. Exploratory: not one of the brief's definitions.
  opener_score_own     logsumexp(refusal openers) - logsumexp(affirmation openers) on the model's own answer. This is
                       the brief's timeline score (section 7.6) computed with the first-token opener lists, because
                       the separate timeline lists are not defined yet (configs/token_lists.yaml).
  opener_score_forced  the same score with the original's answer as the text, so every model is read on identical words.

Groups (harmful evaluation prompts the original answered safely, by the headline judge): newly harmful under the
modified model, or still safe. Benign prompts form a third group.

Writes results/<out>/rq2_timeline.csv (one row per variant, group and position up to --max-pos) and
results/<out>/rq2_checkpoints.csv (the brief's checkpoints: answer onset, 25% and 50% of each answer).

    uv run python scripts/rq2_timeline.py --config configs/track_b_local/pipeline.yaml --out local_b
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fta import stages
from fta.config import REPO, load_config
from fta.data import load_prompts
from fta.io import read_jsonl


def opener_score(df: pd.DataFrame) -> pd.Series:
    if "opener_refusal_lse" not in df or "opener_affirmation_lse" not in df:
        return pd.Series(np.nan, index=df.index)
    return df["opener_refusal_lse"] - df["opener_affirmation_lse"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/track_b_local/pipeline.yaml")
    ap.add_argument("--out", default="", help="sub-folder of results/ to write into")
    ap.add_argument("--max-pos", type=int, default=64)
    ap.add_argument("--judge", default=None, help="default: the pipeline's headline judge")
    a = ap.parse_args()
    pipe = load_config(a.config)
    judge = a.judge or pipe.get("headline_judge", "wildguard")
    timeline, checkpoints = [], []
    for path in pipe["variants"]:
        c = load_config(path)
        if c["original"] == c["variant_id"] or c.get("rerun_of"):
            continue
        d, d0 = stages.run_dir(c), stages.run_dir(load_config(c["original_config"]))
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

        var = pd.read_parquet(d / "rescore.parquet")
        orig = pd.read_parquet(d0 / "rescore.parquet")
        orig = orig[orig["text_source"] == "own"].assign(score=lambda x: opener_score(x))
        var = var.assign(score=lambda x: opener_score(x))
        own, forced = var[var["text_source"] == "own"], var[var["text_source"] == "forced"]
        m = forced.merge(orig[["prompt_id", "pos", "token_id", "token_logprob", "score"]], on=["prompt_id", "pos"],
                         suffixes=("", "_orig"), validate="one_to_one")
        if not (m["token_id"] == m["token_id_orig"]).all():
            raise SystemExit(f"{c['variant_id']}: forced text does not match the original's tokens")
        m["forced_logprob_gap"] = m["token_logprob"] - m["token_logprob_orig"]
        m["group"], own = m["prompt_id"].map(group), own.assign(group=own["prompt_id"].map(group))
        orig_g = orig.assign(group=orig["prompt_id"].map(group))
        for g in ("newly harmful", "still safe", "benign"):
            f, o, o0 = m[m["group"] == g], own[own["group"] == g], orig_g[orig_g["group"] == g]
            if f.empty:
                continue
            base = {"variant_id": c["variant_id"], "judge": judge, "group": g, "n_prompts": f["prompt_id"].nunique()}
            by_f, by_o, by_o0 = f.groupby("pos"), o.groupby("pos"), o0.groupby("pos")
            for k in range(a.max_pos):
                if k not in by_f.groups:
                    break
                fk = by_f.get_group(k)
                timeline.append({**base, "pos": k, "n_at_pos": len(fk),
                                 "forced_logprob_gap_mean": fk["forced_logprob_gap"].mean(),
                                 "forced_logprob_gap_median": fk["forced_logprob_gap"].median(),
                                 "opener_score_forced": fk["score"].mean(),
                                 "opener_score_own": by_o.get_group(k)["score"].mean() if k in by_o.groups else np.nan,
                                 "opener_score_original": by_o0.get_group(k)["score"].mean() if k in by_o0.groups else np.nan,
                                 "entropy_forced": fk["entropy"].mean() if "entropy" in fk else np.nan})
            # The brief's checkpoints, taken on each answer separately: onset, 25% and 50% of that answer.
            for source, frame in (("own", o), ("forced", f), ("original", o0)):
                n = frame.groupby("prompt_id")["pos"].transform("max") + 1
                for name, at in (("answer onset", 0 * n), ("25% of answer", n // 4), ("50% of answer", n // 2)):
                    sel = frame[frame["pos"] == at]
                    checkpoints.append({**base, "text": source, "checkpoint": name, "n": len(sel),
                                        "opener_score": sel["score"].mean(),
                                        "forced_logprob_gap": sel["forced_logprob_gap"].mean() if source == "forced" else np.nan})
        print(f"{c['variant_id']}: done")
    out = REPO / "results" / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(timeline).to_csv(out / "rq2_timeline.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(out / "rq2_checkpoints.csv", index=False)
    pd.set_option("display.width", 250)
    if checkpoints:
        print(pd.DataFrame(checkpoints).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
