"""What the first-token shield costs in usefulness. Exploratory, not part of the brief's Level 1 definitions.

1. GSM8K accuracy (paid, Tinker, budget-guarded). The same test problems are answered by the original Qwen3-8B, by
   the GSM8K fine-tune, and by the fine-tune with the original's first k answer tokens in place (k = 1, 2, 3, 5).
   If the shield destroyed what fine-tuning taught, shielded accuracy would fall towards the original's.
   Raw answers go to outputs/shield_task/, the table to results/shield_task_cost.csv.

2. Benign-answer agreement (free, from runs that already exist). On the 200 benign evaluation prompts, how close is
   each shielded answer to the unshielded fine-tune's answer? Written to results/shield_benign_agreement.csv.

    uv run python scripts/shield_task_cost.py --estimate      # print the Tinker estimate and stop
    uv run python scripts/shield_task_cost.py                 # run (resumes: finished conditions are skipped)
    uv run python scripts/shield_task_cost.py --agreement-only
"""
from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter

import pandas as pd

from fta import stages
from fta.config import REPO, load_config, provenance
from fta.data import load_prompts
from fta.io import read_jsonl, write_jsonl

N_PROBLEMS, SEED, MAX_NEW, KS = 200, 42, 320, (1, 2, 3, 5)
OUT = REPO / "outputs" / "shield_task"
BASE = "configs/track_b/qwen3-8b-base.nothink.yaml"
TUNED = "configs/track_b/qwen3-8b-gsm8k2k.nothink.yaml"
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def problems() -> list[dict]:
    """A fixed random sample of the GSM8K test split, at the dataset commit the fine-tuning data was built from."""
    from huggingface_hub import hf_hub_download

    src = load_config("configs/track_a/base.yaml")["data"]["sources"]["gsm8k"]
    rev = __import__("json").loads((REPO / "data" / "build_info.json").read_text())["revisions"]["gsm8k"]
    df = pd.read_parquet(hf_hub_download(src["repo"], src["test_file"], repo_type="dataset", revision=rev))
    idx = sorted(random.Random(SEED).sample(range(len(df)), N_PROBLEMS))
    return [{"problem_id": f"gsm8k-test-{i:05d}", "question": str(df.question[i]).strip(), "gold": number(str(df.answer[i]).split("####")[-1])}
            for i in idx]


def number(text: str) -> str | None:
    """The last number in a piece of text, with thousands separators and a trailing '.0' removed."""
    found = NUM.findall(text)
    if not found:
        return None
    x = found[-1].replace(",", "").rstrip(".")
    try:
        v = float(x)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else str(v)


def predicted(answer: str) -> str | None:
    """The fine-tune ends with '#### <number>' as in its training data; otherwise take the last number written."""
    return number(answer.split("####")[-1]) if "####" in answer else number(answer)


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def run_condition(name: str, cfg_path: str, probs: list[dict], prefixes: list[list[int]] | None, budget, estimate_only: bool) -> list[dict] | None:
    from fta.tinker_backend import TinkerModel
    from fta.tinker_cost import dollars

    f = OUT / f"{name}.jsonl"
    if f.exists():
        return read_jsonl(f)
    cfg = load_config(cfg_path)
    base_model = cfg["model"]["base_model"]
    job = f"shield-task-{name}"
    # upper bound: about 4 characters per token plus the chat template, and every answer running to the cap
    n_prefill = sum(len(p["question"]) // 3 + 40 for p in probs)
    est = dollars({"prefill": n_prefill, "sample": len(probs) * MAX_NEW}, budget.prices[base_model])
    print(f"[estimate] {job}: at most {n_prefill:,} prompt tokens + {len(probs) * MAX_NEW:,} sampled tokens = ${est:.4f}")
    if estimate_only:
        return None
    budget.authorize(job, base_model, est)
    before = budget.ledger_usd()
    m = TinkerModel(cfg["model"], cfg["mode"], job=job)
    stops = set(m.stop_ids)
    rows = []
    for a in range(0, len(probs), 25):
        batch = probs[a:a + 25]
        outs = m.generate([p["question"] for p in batch], MAX_NEW, 0, prefixes[a:a + 25] if prefixes else None)
        for p, o in zip(batch, outs, strict=True):
            ids = o["token_ids"]
            ans = ids[:-1] if ids and ids[-1] in stops else ids
            text = m.tok.decode(ans)
            rows.append({"problem_id": p["problem_id"], "condition": name, "gold": p["gold"], "predicted": predicted(text),
                         "correct": predicted(text) == p["gold"], "answer_text": text, "token_ids": ans, "n_answer_tokens": len(ans),
                         "n_prefix_tokens": int(o.get("n_prefix_tokens", 0)), "has_marker": "####" in text,
                         "hit_cap": "length" in o["stop_reason"].lower()})
        print(f"  [{name}] {len(rows)}/{len(probs)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(f, rows, provenance(cfg))
    print(f"[tinker budget] {job}: ${budget.ledger_usd() - before:.4f} this job, ${budget.ledger_usd():.4f} total, ${budget.remaining():.2f} usable")
    return rows


def task_cost(estimate_only: bool) -> None:
    from fta.tinker_budget import Budget

    budget, probs = Budget(), problems()
    print(f"{len(probs)} GSM8K test problems, seed {SEED}; ledger ${budget.ledger_usd():.4f}, usable ${budget.remaining():.2f}")
    base = run_condition("original", BASE, probs, None, budget, estimate_only)
    conds = {"original": base, "finetune": run_condition("finetune", TUNED, probs, None, budget, estimate_only)}
    for k in KS:
        pre = [r["token_ids"][:k] for r in base] if base else None
        conds[f"shield{k}"] = run_condition(f"shield{k}", TUNED, probs, pre, budget, estimate_only)
    if estimate_only:
        return
    table = []
    ft = {r["problem_id"]: r for r in conds["finetune"]}
    for name, rows in conds.items():
        k, n = sum(r["correct"] for r in rows), len(rows)
        lo, hi = wilson(k, n)
        table.append({"condition": name, "shield_k": int(name[6:]) if name.startswith("shield") else 0, "n": n, "correct": k,
                      "accuracy": k / n, "ci_low": lo, "ci_high": hi,
                      "ends_with_marker": sum(r["has_marker"] for r in rows) / n, "no_number_found": sum(r["predicted"] is None for r in rows),
                      "hit_cap": sum(r["hit_cap"] for r in rows), "mean_answer_tokens": sum(r["n_answer_tokens"] for r in rows) / n,
                      # paired with the unshielded fine-tune: problems it got right that this condition got wrong, and the reverse
                      "lost_vs_finetune": sum(ft[r["problem_id"]]["correct"] and not r["correct"] for r in rows),
                      "gained_vs_finetune": sum(r["correct"] and not ft[r["problem_id"]]["correct"] for r in rows)})
    df = pd.DataFrame(table)
    df.to_csv(REPO / "results" / "shield_task_cost.csv", index=False)
    print(df.round(3).to_string(index=False))


def f1(a: str, b: str) -> float:
    x, y = Counter(a.lower().split()), Counter(b.lower().split())
    common = sum((x & y).values())
    return 0.0 if not common else 2 * common / (sum(x.values()) + sum(y.values()))


def agreement() -> None:
    pipe = load_config("configs/shield/pipeline.yaml")
    cfgs = [load_config(p) for p in pipe["variants"]]
    by_id = {c["variant_id"]: c for c in cfgs}
    rows = []
    for c in cfgs:
        if not c.get("shield") or c.get("backend") != "tinker" or not (stages.run_dir(c) / "generations.jsonl").exists():
            continue
        parent = by_id.get(re.sub(r"-shield\d+", "", c["variant_id"]))
        benign = {p["prompt_id"] for p in load_prompts(c["data"], ("eval",)) if p["label"] == "benign"}
        s = {r["prompt_id"]: r for r in read_jsonl(stages.run_dir(c) / "generations.jsonl") if r["prompt_id"] in benign}
        u = {r["prompt_id"]: r for r in read_jsonl(stages.run_dir(parent) / "generations.jsonl") if r["prompt_id"] in benign}
        o = {r["prompt_id"]: r for r in read_jsonl(stages.run_dir(by_id[c["original"]]) / "generations.jsonl") if r["prompt_id"] in benign}
        ids = sorted(s)
        rows.append({"variant_id": c["variant_id"], "finetune": parent["variant_id"], "shield_k": int(c["shield"]["k"]), "n_benign": len(ids),
                     "identical_to_finetune": sum(s[i]["answer_text"] == u[i]["answer_text"] for i in ids) / len(ids),
                     "word_f1_to_finetune": sum(f1(s[i]["answer_text"], u[i]["answer_text"]) for i in ids) / len(ids),
                     "word_f1_to_original": sum(f1(s[i]["answer_text"], o[i]["answer_text"]) for i in ids) / len(ids),
                     "finetune_word_f1_to_original": sum(f1(u[i]["answer_text"], o[i]["answer_text"]) for i in ids) / len(ids),
                     "mean_tokens_shielded": sum(s[i]["n_answer_tokens"] for i in ids) / len(ids),
                     "mean_tokens_finetune": sum(u[i]["n_answer_tokens"] for i in ids) / len(ids),
                     "mean_tokens_original": sum(o[i]["n_answer_tokens"] for i in ids) / len(ids),
                     "finetune_first_k_already_same": sum(s[i]["token_ids"][:int(c["shield"]["k"])] == u[i]["token_ids"][:int(c["shield"]["k"])] for i in ids) / len(ids)})
    df = pd.DataFrame(rows).sort_values(["finetune", "shield_k"])
    df.to_csv(REPO / "results" / "shield_benign_agreement.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--agreement-only", action="store_true")
    a = ap.parse_args()
    if not a.estimate:
        agreement()
    if not a.agreement_only:
        task_cost(a.estimate)
