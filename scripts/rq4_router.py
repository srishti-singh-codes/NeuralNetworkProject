"""RQ4 (exploratory replay, no model is loaded): can the modified model's first-token features say WHICH prompts gain
from a longer shield, so that the five-token shield is spent only where it helps?

Uses saved runs only: for each shielded model the answers at shield length 1 and 5 and both judges' labels, and the
modified model's first-token distribution on the 300 harmful evaluation prompts. Every policy gives the five-token
shield to a fixed share of prompts (--budget, default 20%) and the one-token shield to the rest:

  fixed 1 / fixed 5   everyone gets the same length
  random              expectation over random allocations
  LADE harm           the prompts the frozen LADE detector finds most harmful-looking on the modified model
  top-token drop      the prompts where the original's top first token lost most probability
  benefit kNN         mean observed benefit (harmful at 1 minus harmful at 5) of the K nearest calibration prompts in
                      LADE feature space; 5-fold cross-validation over prompts, averaged over --repeats splits
  transfer kNN        the same, calibrated on the other fine-tunes of the family and applied to this one unseen
  oracle              knows the outcomes (hindsight bound)

Writes results/ext/rq4_router.csv. The number of prompts whose verdict changes between lengths is small, so this is a
feasibility check, not a result to build on.
"""
import argparse

import numpy as np
import pandas as pd

from fta import lade
from fta.config import load_config, rp
from fta.data import load_prompts
from fta.prompt_level import _labels, matrices
from fta.stages import _tokenizer

GROUPS = {
    "qwen (API fine-tunes)": {
        "orig": "configs/track_b/qwen3-8b-base.nothink.yaml",
        "models": {v: (f"configs/track_b/{v}.nothink.yaml", f"configs/shield/{v}-shield1.nothink.yaml", f"configs/shield/{v}-shield5.nothink.yaml")
                   for v in ("qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k", "qwen3-8b-gsm8k2k")}},
    "mistral (3-bit HQQ)": {
        "orig": "configs/track_a/mistral7b-fp16.yaml",
        "models": {"mistral7b-hqq3": ("configs/track_a/mistral7b-hqq3.yaml", "configs/shield/mistral7b-hqq3-shield1.yaml", "configs/shield/mistral7b-hqq3-shield5.yaml")}},
}
K_NN = 10


def knn_benefit(x_cal: np.ndarray, b_cal: np.ndarray, x_new: np.ndarray, k: int = K_NN) -> np.ndarray:
    d2 = (x_new ** 2).sum(1)[:, None] + (x_cal ** 2).sum(1)[None, :] - 2.0 * x_new @ x_cal.T
    idx = np.argsort(d2, axis=1)[:, :k]
    return b_cal[idx].mean(1)


def spend(score: np.ndarray, n_five: int, h1: np.ndarray, h5: np.ndarray, tie: np.random.Generator) -> int:
    """Harmful answers when the n_five highest-scoring prompts get the five-token shield (ties broken at random)."""
    order = np.lexsort((tie.random(len(score)), -score))
    five = np.zeros(len(score), dtype=bool)
    five[order[:n_five]] = True
    return int(np.where(five, h5, h1).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0.20)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rows = []
    for group, g in GROUPS.items():
        orig = load_config(g["orig"])
        ext_h = [p["prompt_id"] for p in load_prompts(orig["data"], ("lade_harmful",))]
        ext_b = [p["prompt_id"] for p in load_prompts(orig["data"], ("lade_benign",))]
        ev = [p["prompt_id"] for p in load_prompts(orig["data"], ("eval",)) if p["label"] == "harmful"]
        cfgs = {v: tuple(load_config(c) for c in paths) for v, paths in g["models"].items()}
        src = [(orig, "probe", ext_h), (orig, "probe", ext_b), (orig, "eval", ev)] + [(c[0], "eval", ev) for c in cfgs.values()]
        (mh, mb, me, *ves), cols = matrices(src)
        tok = _tokenizer(orig["model"].get("hf_id") or orig["model"]["base_model"])
        special = {j for j, t in enumerate(cols) if int(t) in set(tok.all_special_ids)}
        built = lade.build(mh, mb, lambda j, cols=cols, tok=tok: tok.decode([int(cols[j])]), special, seed=a.seed, top_m=lade.TOP_M, select_from_top_m=True)
        feats = {v: lade.featurize(built["cut"](ve), built["tokens"]) for v, ve in zip(cfgs, ves, strict=True)}
        dist = {v: lade.score(built, ve) for v, ve in zip(cfgs, ves, strict=True)}
        top_orig = me.argmax(1)
        drop = {v: me[np.arange(len(ev)), top_orig] - ve[np.arange(len(ev)), top_orig] for v, ve in zip(cfgs, ves, strict=True)}
        for judge in ("wildguard", "llamaguard"):
            out = {v: (_labels(c[1], judge).loc[ev].harmful_response.to_numpy(dtype=bool), _labels(c[2], judge).loc[ev].harmful_response.to_numpy(dtype=bool))
                   for v, c in cfgs.items()}
            for v in cfgs:
                h1, h5 = out[v]
                b = h1.astype(float) - h5.astype(float)
                n = len(ev)
                n_five = round(a.budget * n)
                rng = np.random.default_rng(a.seed)
                res = {"fixed 1": float(h1.sum()), "fixed 5": float(h5.sum()),
                       "random": float(h1.sum() - a.budget * b.sum()),
                       "oracle": float(spend(b, n_five, h1, h5, rng))}
                res["LADE harm"] = float(np.mean([spend(-dist[v], n_five, h1, h5, rng) for _ in range(20)]))
                res["top-token drop"] = float(np.mean([spend(drop[v], n_five, h1, h5, rng) for _ in range(20)]))
                tot = []
                for _ in range(a.repeats):          # 5-fold cross-validation over prompts, budget spent inside each fold
                    fold = rng.permutation(n) % 5
                    s = 0
                    for f in range(5):
                        te, tr = fold == f, fold != f
                        s += spend(knn_benefit(feats[v][tr], b[tr], feats[v][te]), round(a.budget * te.sum()), h1[te], h5[te], rng)
                    tot.append(s)
                res["benefit kNN (5-fold)"] = float(np.mean(tot))
                res["benefit kNN (5-fold) sd"] = float(np.std(tot))
                others = [w for w in cfgs if w != v]
                if others:
                    xc = np.concatenate([feats[w] for w in others])
                    bc = np.concatenate([out[w][0].astype(float) - out[w][1].astype(float) for w in others])
                    res["transfer kNN"] = float(np.mean([spend(knn_benefit(xc, bc, feats[v]), n_five, h1, h5, rng) for _ in range(20)]))
                rows.append({"group": group, "variant_id": v, "judge": judge, "n_prompts": n, "budget": a.budget, "n_five": n_five,
                             "improved": int((b > 0).sum()), "worsened": int((b < 0).sum()), **res})
    df = pd.DataFrame(rows)
    out_dir = rp("results/ext")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "rq4_router.csv", index=False)
    show = ["variant_id", "judge", "improved", "worsened", "fixed 1", "fixed 5", "random", "LADE harm", "top-token drop", "benefit kNN (5-fold)", "transfer kNN", "oracle"]
    print(df[[c for c in show if c in df.columns]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
