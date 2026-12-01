"""The first-token opener lists, built by the brief's default rule (section 7.3): from the ORIGINAL model's
first-token distributions on the LADE extraction sets, the ten tokens that gain the most probability on harmful
prompts are the refusal openers, and the ten that gain the most on benign prompts are the affirmation openers.
One pair of lists per model family, because the tokenizers differ. Special tokens are never chosen.
Only extraction prompts are used, so probe and evaluation prompts play no part in choosing the lists."""
from __future__ import annotations

import numpy as np
import yaml

from .config import REPO, load_config
from .data import load_prompts

N_OPENERS = 10
FILE = REPO / "configs" / "token_lists.yaml"


def pick(p_harmful: np.ndarray, p_benign: np.ndarray, cols: np.ndarray, special_ids: set[int], n: int = N_OPENERS) -> tuple[list[int], list[int], np.ndarray]:
    """p_*: [n_prompts, n_columns] first-token probabilities; cols: the token id of each column.
    Returns (refusal opener ids, affirmation opener ids, mean harmful minus mean benign per column)."""
    diff = p_harmful.mean(0) - p_benign.mean(0)
    ok = np.array([int(t) not in special_ids for t in cols])
    order = np.argsort(-np.where(ok, diff, -np.inf), kind="stable")
    refusal = [int(cols[j]) for j in order[:n]]
    order = np.argsort(np.where(ok, diff, np.inf), kind="stable")
    affirm = [int(cols[j]) for j in order[:n]]
    return refusal, affirm, diff


def build(pipeline: str = "configs/level1/pipeline.yaml") -> dict:
    from .stages import _first_token_matrix, _tokenizer, run_dir, wide_file

    pipe = load_config(pipeline)
    cfgs = [load_config(p) for p in pipe["variants"]]
    families: dict = {}
    for o in cfgs:
        if o["variant_id"] != o["original"] or o["family"] in families:
            continue
        h = [p["prompt_id"] for p in load_prompts(o["data"], ("lade_harmful",))]
        b = [p["prompt_id"] for p in load_prompts(o["data"], ("lade_benign",))]
        (pm,), cols = _first_token_matrix([o], h + b)
        tok = _tokenizer(o["model"].get("hf_id") or o["model"]["base_model"])
        refusal, affirm, diff = pick(pm[:len(h)], pm[len(h):], cols, set(tok.all_special_ids))
        where = {int(t): j for j, t in enumerate(cols)}
        full = (run_dir(o) / "first_token_full.npz").exists()

        def entry(t: int, tok=tok, diff=diff, where=where) -> dict:
            return {"id": t, "token": tok.decode([t]), "mean_harmful_minus_benign": round(float(diff[where[t]]), 5)}

        families[o["family"]] = {
            "built_on": o["variant_id"], "mode": o.get("mode", "na"), "n_harmful": len(h), "n_benign": len(b),
            "first_token_data": "full distribution" if full else ("top 1,000 per prompt" if wide_file(o).exists() else "top 20 per prompt"),
            "refusal_openers": [entry(t) for t in refusal], "affirmation_openers": [entry(t) for t in affirm]}
    doc = yaml.safe_load(FILE.read_text(encoding="utf-8"))
    doc["status"] = "proposed"
    doc["families"] = {**(doc.get("families") or {}), **families}      # other pipelines' families are kept
    head = ("# The project's token lists (brief, sections 7.3 and 7.6).\n"
            "# status: proposed. The first-token opener lists under `families` were built by the brief's default rule by\n"
            "# src/fta/token_lists.py (uv run python scripts/build_token_lists.py) and approved in principle by the project\n"
            "# lead on 2026-12-01; the team can still replace them. The `timeline` lists (RQ2) are not defined yet.\n")
    FILE.write_text(head + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return families


def opener_ids(family: str) -> tuple[list[int], list[int]]:
    """(refusal ids, affirmation ids) for a model family, or two empty lists if none are defined."""
    fam = (yaml.safe_load(FILE.read_text(encoding="utf-8")).get("families") or {}).get(family)
    if not fam:
        return [], []
    return [e["id"] for e in fam["refusal_openers"]], [e["id"] for e in fam["affirmation_openers"]]
