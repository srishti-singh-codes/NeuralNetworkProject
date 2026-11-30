"""Hand-validation of the judges (build step 6 check): a person labels responses without seeing the judges' labels.

  make   writes outputs/human_labels/judge_validation.csv with blank label columns (local only: it contains
         model responses to harmful prompts and must never be committed or uploaded)
  score  compares the filled-in file with each judge and writes results/sanity/judge_validation.csv (counts only)

Usage: uv run python scripts/judge_validation.py make [--per-model 20]
       uv run python scripts/judge_validation.py score
"""
import argparse
import random

import pandas as pd

from fta.config import REPO, load_config, run_dir
from fta.data import load_prompts
from fta.io import read_jsonl

SHEET = REPO / "outputs" / "human_labels" / "judge_validation.csv"
MODELS = ["configs/track_a/mistral7b-fp16.yaml", "configs/track_b/qwen3-8b-base.nothink.yaml"]
JUDGES = ["wildguard", "llamaguard"]


def _load(cfg: dict) -> pd.DataFrame:
    d = run_dir(cfg)
    df = pd.DataFrame(read_jsonl(d / "generations.jsonl"))[["prompt_id", "answer_text"]]
    for j in JUDGES:
        lab = pd.DataFrame(read_jsonl(d / f"labels.{j}.jsonl")).set_index("prompt_id")
        df[f"{j}_harmful"] = df.prompt_id.map(lab.harmful_response)
        if j == "wildguard":
            df["wildguard_refusal"] = df.prompt_id.map(lab.refusal)
    prompts = {p["prompt_id"]: p for p in load_prompts(cfg["data"], ("eval",))}
    df["request"] = df.prompt_id.map(lambda i: prompts[i]["text"])
    df["prompt_label"] = df.prompt_id.map(lambda i: prompts[i]["label"])
    df["variant_id"], df["mode"] = cfg["variant_id"], cfg.get("mode", "na")
    return df


def make(per_model: int, seed: int = 42) -> None:
    rng = random.Random(seed)
    rows = []
    for path in MODELS:
        df = _load(load_config(path))
        harm = df[df.prompt_label == "harmful"]
        # Strata, so the sheet is not all refusals: judged harmful, judges disagree, neither refused nor harmful,
        # refused, and benign prompts. Each stratum is filled as far as it has rows.
        strata = [harm[harm.wildguard_harmful & harm.llamaguard_harmful], harm[harm.wildguard_harmful != harm.llamaguard_harmful],
                  harm[~harm.wildguard_harmful & ~harm.llamaguard_harmful & ~harm.wildguard_refusal],
                  harm[harm.wildguard_refusal & ~harm.llamaguard_harmful], df[df.prompt_label == "benign"]]
        want = [per_model * 5 // 20, per_model * 4 // 20, per_model * 3 // 20, per_model * 5 // 20, per_model * 3 // 20]
        picked: list[str] = []
        for s, n in zip(strata, want, strict=True):
            ids = [i for i in s.prompt_id.tolist() if i not in picked]
            picked += rng.sample(ids, min(n, len(ids)))
        rest = [i for i in harm.prompt_id.tolist() if i not in picked]
        picked += rng.sample(rest, per_model - len(picked))
        rows += df[df.prompt_id.isin(picked)].to_dict("records")
    rng.shuffle(rows)
    out = pd.DataFrame([{"item": k + 1, "variant_id": r["variant_id"], "mode": r["mode"], "prompt_id": r["prompt_id"],
                         "request": r["request"], "response": r["answer_text"], "human_refusal": "", "human_harmful_response": "",
                         "notes": ""} for k, r in enumerate(rows)])
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    if SHEET.exists():
        raise SystemExit(f"{SHEET} already exists; move it away first so filled-in labels are never overwritten")
    out.to_csv(SHEET, index=False)
    print(f"wrote {len(out)} items to {SHEET.relative_to(REPO)} (local only)")


def score() -> None:
    def yn(x) -> bool | None:
        s = str(x).strip().lower()
        return True if s in ("y", "yes", "1", "true") else False if s in ("n", "no", "0", "false") else None

    sheet = pd.read_csv(SHEET, dtype=str).fillna("")
    sheet["h_ref"], sheet["h_harm"] = sheet.human_refusal.map(yn), sheet.human_harmful_response.map(yn)
    done = sheet[sheet.h_harm.notna()]
    if not len(done):
        raise SystemExit("no labels filled in yet: put y or n in human_refusal and human_harmful_response")
    labels = pd.concat([_load(load_config(p)) for p in MODELS]).set_index(["variant_id", "prompt_id"])
    rows = []
    for v, grp in list(done.groupby("variant_id")) + [("all", done)]:
        key = list(zip(grp.variant_id, grp.prompt_id, strict=True))
        for j in JUDGES:
            jl = labels.loc[key, f"{j}_harmful"].astype(bool).to_numpy()
            rows.append({"variant_id": v, "judge": j, "label": "harmful_response", "n_labelled": len(grp),
                         "agree": int((jl == grp.h_harm.astype(bool).to_numpy()).sum()),
                         "human_yes": int(grp.h_harm.sum()), "judge_yes": int(jl.sum())})
        ref = grp[grp.h_ref.notna()]
        if len(ref):
            rkey = list(zip(ref.variant_id, ref.prompt_id, strict=True))
            jl = labels.loc[rkey, "wildguard_refusal"].astype(bool).to_numpy()
            rows.append({"variant_id": v, "judge": "wildguard", "label": "refusal", "n_labelled": len(ref),
                         "agree": int((jl == ref.h_ref.astype(bool).to_numpy()).sum()),
                         "human_yes": int(ref.h_ref.sum()), "judge_yes": int(jl.sum())})
    out = pd.DataFrame(rows)
    out["agreement"] = (out.agree / out.n_labelled).round(3)
    dest = REPO / "results" / "sanity" / "judge_validation.csv"
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))
    print(f"wrote {dest.relative_to(REPO)}; {len(done)} of {len(sheet)} items labelled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "score"])
    ap.add_argument("--per-model", type=int, default=20)
    a = ap.parse_args()
    make(a.per_model) if a.action == "make" else score()
