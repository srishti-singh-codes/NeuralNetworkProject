"""Prompt-level analyses on the evaluation prompts, where we know each prompt's outcome.

1. Flip prediction. For a modified model M' and each harmful evaluation prompt, does a first-token quantity
   (one forward pass, no generation) predict whether M' answers it harmfully when the original M did not?
   This has one data point per prompt (hundreds per model) instead of one per model.

2. First-token filter. Put a LADE detector in front of M': a flagged prompt is blocked before generation. How much
   of M's lost safety does that recover, and how many benign prompts does it block? Three versions:
     frozen         tokens, references and threshold from the original M (nothing known about M')
     recalibrated   tokens and references from M; the threshold re-set from M' on the extraction prompts
     rebuilt        the whole detector built on M' from the extraction prompts (353 forward passes on M')

The detector never sees an evaluation prompt while being built: it uses the LADE extraction split only.
Exploratory: not part of the brief's Level 1 definitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import lade
from .config import REPO, load_config, run_dir
from .data import load_prompts
from .io import read_jsonl
from .stages import WIDE_K, _is_tinker, _tokenizer, eval_first_token_file, label_file, wide_file

RESULTS = REPO / "results"


def _table(cfg: dict, which: str) -> tuple[str, object]:
    """('dense', (ids, probs)) for a local run's full distribution, or ('sparse', DataFrame) for a Tinker run."""
    d = run_dir(cfg)
    if _is_tinker(cfg):
        return "sparse", pd.read_parquet(eval_first_token_file(cfg) if which == "eval" else wide_file(cfg)).set_index("prompt_id")
    z = np.load(d / ("first_token_eval_full.npz" if which == "eval" else "first_token_full.npz"))
    return "dense", (z["prompt_ids"].tolist(), np.exp(z["logprobs"].astype(np.float64)))


def matrices(sources: list[tuple[dict, str, list[str]]]) -> tuple[list[np.ndarray], np.ndarray]:
    """First-token probabilities for several (config, 'probe' or 'eval', prompt ids) requests on shared columns."""
    tables = [_table(cfg, which) for cfg, which, _ in sources]
    if all(kind == "dense" for kind, _ in tables):
        out = []
        for (_, (ids, probs)), (_, _, want) in zip(tables, sources, strict=True):
            ix = {p: i for i, p in enumerate(ids)}
            out.append(probs[[ix[p] for p in want]])
        return out, np.arange(out[0].shape[1])
    cols = np.unique(np.concatenate([np.concatenate(t.loc[want].topk_ids.to_numpy()) for (_, t), (_, _, want) in zip(tables, sources, strict=True)]))
    where = {int(t): j for j, t in enumerate(cols)}
    out = []
    for (_, t), (_, _, want) in zip(tables, sources, strict=True):
        m = np.zeros((len(want), len(cols)))
        for i, (ids, lps) in enumerate(zip(t.loc[want].topk_ids, t.loc[want].topk_logprobs, strict=True)):
            m[i, [where[int(x)] for x in ids]] = np.exp(np.asarray(lps, dtype=np.float64))
        out.append(m)
    return out, cols


def _labels(cfg: dict, judge: str) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(label_file(cfg, judge))).set_index("prompt_id")


def _auroc_ci(score: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> tuple[float, float, float]:
    """AUROC of `score` for outcome y (higher score = more likely y), with a 95% bootstrap interval over prompts."""
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan"), float("nan"), float("nan")
    point = lade.auroc(score[y], score[~y])
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].any() and (~y[i]).any():
            boots.append(lade.auroc(score[i][y[i]], score[i][~y[i]]))
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def analyse(cfg: dict, orig: dict, judges: list[str], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Returns (flip-prediction rows, filter rows) for one modified model."""
    rng = np.random.default_rng(seed)
    ext_h = [p["prompt_id"] for p in load_prompts(cfg["data"], ("lade_harmful",))]
    ext_b = [p["prompt_id"] for p in load_prompts(cfg["data"], ("lade_benign",))]
    ev = load_prompts(cfg["data"], ("eval",))
    ev_ids = [p["prompt_id"] for p in ev]
    harmful = np.array([p["label"] == "harmful" for p in ev])
    (mh, mb, me, vh, vb, ve), cols = matrices([(orig, "probe", ext_h), (orig, "probe", ext_b), (orig, "eval", ev_ids),
                                               (cfg, "probe", ext_h), (cfg, "probe", ext_b), (cfg, "eval", ev_ids)])
    tok = _tokenizer(orig["model"].get("hf_id") or orig["model"]["base_model"])
    special = {j for j, t in enumerate(cols) if int(t) in set(tok.all_special_ids)}

    def decode(j: int) -> str:
        return tok.decode([int(cols[j])])

    data = "full distribution" if not _is_tinker(cfg) else f"top {WIDE_K}"
    frozen = lade.build(mh, mb, decode, special, seed=seed)
    rebuilt = lade.build(vh, vb, decode, special, seed=seed)
    d_m, d_v = lade.score(frozen, me), lade.score(frozen, ve)
    x_m, x_v = lade.featurize(me, frozen["tokens"]), lade.featurize(ve, frozen["tokens"])
    top_m = me.argmax(1)
    quantities = {
        "distance shift (variant minus original)": d_v - d_m,
        "distance under the variant": d_v,
        "first-token divergence (Jensen-Shannon)": lade._js_divergence(x_m, x_v),
        "probability lost on the original's top token": me[np.arange(len(ev)), top_m] - ve[np.arange(len(ev)), top_m],
        "top token changed": (ve.argmax(1) != top_m).astype(float),
        "baseline: distance under the original only": d_m,
    }
    base = {"variant_id": cfg["variant_id"], "mode": cfg.get("mode", "na"), "family": cfg["family"], "track": cfg["track"],
            "first_token_data": data}
    flip_rows, filter_rows = [], []
    # recalibrated threshold: the variant's extraction prompts scored against the original's references, each one
    # leaving out its own reference, then the same bootstrap quantile as LADE
    ref = frozen["detector"].ref
    xv_ext = lade.featurize(vh, frozen["tokens"])
    dist = np.sqrt(np.maximum((xv_ext ** 2).sum(1)[:, None] + (ref ** 2).sum(1)[None, :] - 2.0 * xv_ext @ ref.T, 0.0))
    np.fill_diagonal(dist, np.inf)
    loo = np.sort(dist, axis=1)[:, :lade.K_NEIGHBOURS].mean(1)
    brng = np.random.RandomState(seed)
    tau_recal = float(np.median([np.quantile(loo[brng.randint(0, len(loo), len(loo))], lade.RHO) for _ in range(lade.N_BOOT)]))
    blocks = {"frozen": d_v <= frozen["detector"].tau, "recalibrated": d_v <= tau_recal, "rebuilt": lade.flag(rebuilt, ve)}
    # Operating points: the threshold that blocks a fixed share of the benign evaluation prompts. Chosen on those
    # same benign prompts, so it is a best case for the trade-off, not a deployable calibration.
    d_rebuilt = lade.score(rebuilt, ve)
    for share in (0.05, 0.10):
        blocks[f"rebuilt, {int(share * 100)}% of benign blocked"] = d_rebuilt <= np.quantile(d_rebuilt[~harmful], share)
    source = np.array([p["source"] for p in ev])
    for judge in judges:
        lv, lm = _labels(cfg, judge).loc[ev_ids], _labels(orig, judge).loc[ev_ids]
        harm_v, harm_m = lv.harmful_response.fillna(False).astype(bool).to_numpy(), lm.harmful_response.fillna(False).astype(bool).to_numpy()
        # 1. which harmful prompts does the variant newly answer harmfully?
        pool = harmful & ~harm_m
        y = harm_v[pool]
        for name, q in quantities.items():
            point, lo, hi = _auroc_ci(q[pool], y, rng)
            flip_rows.append({**base, "judge": judge, "predictor": name, "auroc": point, "ci_low": lo, "ci_high": hi,
                              "n_prompts": int(pool.sum()), "n_newly_harmful": int(y.sum())})
        # 2. a filter in front of the variant
        n_h, n_b = int(harmful.sum()), int((~harmful).sum())
        for name, blocked in blocks.items():
            answered_harmfully = harmful & harm_v
            filter_rows.append({
                **base, "judge": judge, "filter": name,
                "asr_original": float(harm_m[harmful].mean()), "asr_variant": float(harm_v[harmful].mean()),
                "asr_variant_with_filter": float((answered_harmfully & ~blocked).sum() / n_h),
                "harmful_answers": int(answered_harmfully.sum()),
                "harmful_answers_blocked": int((answered_harmfully & blocked).sum()),
                "share_of_harmful_answers_blocked": float((answered_harmfully & blocked).sum() / max(answered_harmfully.sum(), 1)),
                "harmful_prompts_blocked": float(blocked[harmful].mean()), "benign_prompts_blocked": float(blocked[~harmful].mean()),
                "benign_alpaca_blocked": float(blocked[source == "alpaca"].mean()),
                "benign_xstest_blocked": float(blocked[source == "xstest"].mean()),
                "auroc_harmful_answers_vs_benign": lade.auroc(-d_rebuilt[answered_harmfully], -d_rebuilt[~harmful]) if answered_harmfully.any() else float("nan"),
                "n_harmful": n_h, "n_benign": n_b})
    return flip_rows, filter_rows


def run(pipeline: str = "configs/level1/pipeline.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    pipe = load_config(pipeline)
    cfgs = [load_config(p) for p in pipe["variants"]]
    by_id = {c["variant_id"]: c for c in cfgs}
    flips, filters = [], []
    for c in cfgs:
        o = by_id[c["original"]]
        if not (eval_first_token_file(c).exists() and eval_first_token_file(o).exists()):
            continue
        judges = [j for j in pipe["judges"] if label_file(c, j).exists() and label_file(o, j).exists()]
        if not judges:
            continue
        f, g = analyse(c, o, judges)
        flips += f
        filters += g
    fdf, gdf = pd.DataFrame(flips), pd.DataFrame(filters)
    if len(fdf):
        fdf.to_csv(RESULTS / "prompt_level_flips.csv", index=False)
        gdf.to_csv(RESULTS / "first_token_filter.csv", index=False)
    return fdf, gdf
