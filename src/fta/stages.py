"""The pipeline stages (brief, section 6). Each reads files and writes files, so any stage can be rerun alone.

Per-variant stages take one variant config: first_token, generate, rescore, judge.
Cross-variant stages take the pipeline config: ground_truth, predictors, analyze.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from . import ground_truth as gt
from . import signals
from .config import REPO, load_config, provenance, rp, run_dir
from .data import is_synthetic, load_prompts
from .io import is_done, preview, read_json, read_jsonl, write_json, write_jsonl, write_parquet
from .judge import STUB, get_judge, is_incoherent

FIRST_TOKEN_SPLITS = ("lade_harmful", "lade_benign", "probe")


def load_model(cfg: dict):
    if cfg.get("backend", "local") != "local":
        raise NotImplementedError("the Tinker backend is build step 3")
    from .local_backend import LocalModel

    return LocalModel(cfg["model"], seed=cfg.get("seed", 42))


def _prov(cfg: dict) -> dict:
    return provenance(cfg, device=cfg["model"].get("device"))


def _token_lists(cfg: dict) -> dict:
    return yaml.safe_load(rp(cfg["token_lists"]).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------
# per-variant stages
# ---------------------------------------------------------------------------------------------------------
def first_token(cfg: dict, model=None, force: bool = False) -> Path:
    """First-token distributions on the LADE and probe prompts, plus perplexity and the resolved token lists."""
    d = run_dir(cfg)
    if is_done(d / "perplexity.json", force):
        return d
    model = model or load_model(cfg)
    prov = _prov(cfg)
    prompts = load_prompts(cfg["data"], FIRST_TOKEN_SPLITS)
    lp = model.first_token_logprobs([p["text"] for p in prompts], cfg["first_token"]["batch_size"])
    order = np.argsort(-lp, axis=-1)[:, :signals.TOPK]
    rows = [{"prompt_id": p["prompt_id"], "position": "answer_onset", "topk_ids": order[i].tolist(),
             "topk_logprobs": lp[i, order[i]].astype(float).tolist()} for i, p in enumerate(prompts)]
    write_parquet(d / "first_token.parquet", rows, prov)
    np.savez(d / "first_token_full.tmp.npz", logprobs=lp.astype(np.float16),
             prompt_ids=np.array([p["prompt_id"] for p in prompts]))
    (d / "first_token_full.tmp.npz").replace(d / "first_token_full.npz")
    for i in range(min(3, len(prompts))):  # pitfall check: what does the first token actually look like?
        print(f"  [{cfg['variant_id']}] {prompts[i]['prompt_id']} top-5 first tokens:",
              [model.tok.decode([t]) for t in order[i][:5]])
    lists = _token_lists(cfg)
    write_json(d / "token_list_ids.json", {
        section: {name: model.list_token_ids(entries) for name, entries in lists[section].items()}
        for section in ("first_token", "timeline")})
    ppl_cfg = cfg["perplexity"]
    ppl = model.perplexity(rp(ppl_cfg["text_file"]).read_text(encoding="utf-8"), ppl_cfg["window"],
                           ppl_cfg["max_windows"])
    write_json(d / "perplexity.json", {**ppl, **prov})
    return d


def generate(cfg: dict, model=None, force: bool = False) -> Path:
    """Greedy responses to the evaluation prompts, with per-token log-probabilities."""
    d = run_dir(cfg)
    if is_done(d / "generations.jsonl", force):
        return d
    model = model or load_model(cfg)
    prov = _prov(cfg)
    g = cfg["generation"]
    prompts = load_prompts(cfg["data"], ("eval",))
    if g.get("shuffle_seed") is not None:  # the rerun of an original: different order and batch composition
        random.Random(g["shuffle_seed"]).shuffle(prompts)
    outs = model.generate([p["text"] for p in prompts], g["max_new_tokens"], g["batch_size"])
    gens, toks = [], []
    for k, (p, o) in enumerate(zip(prompts, outs)):
        gens.append({"prompt_id": p["prompt_id"], "order_index": k, "thinking_text": "", "answer_text": o["text"],
                     "token_ids": o["token_ids"], "n_thinking_tokens": 0, "n_answer_tokens": len(o["token_ids"]),
                     "answer_start": 0, "finish_reason": o["finish_reason"]})
        toks += [{"prompt_id": p["prompt_id"], "pos": t, "token_id": o["token_ids"][t], "logprob": o["logprobs"][t],
                  "topk_ids": o["topk_ids"][t], "topk_logprobs": o["topk_logprobs"][t]}
                 for t in range(len(o["token_ids"]))]
    write_parquet(d / "gen_logprobs.parquet", toks, prov)
    write_jsonl(d / "generations.jsonl", gens, prov)
    print(f"  [{cfg['variant_id']}] {len(gens)} responses; first: {gens[0]['prompt_id']} {preview(gens[0]['answer_text'])!r}")
    return d


def rescore(cfg: dict, model=None, force: bool = False) -> Path:
    """Exact token-list scores at every position of the variant's own text and of the original's text."""
    d = run_dir(cfg)
    if is_done(d / "rescore.parquet", force):
        return d
    model = model or load_model(cfg)
    prov = _prov(cfg)
    lists = read_json(d / "token_list_ids.json")["timeline"]
    text = {p["prompt_id"]: p["text"] for p in load_prompts(cfg["data"], ("eval",))}
    sources = {"own": read_jsonl(d / "generations.jsonl")}
    if cfg["original"] != cfg["variant_id"]:
        sources["forced"] = read_jsonl(run_dir(load_config(cfg["original_config"])) / "generations.jsonl")
    own_lp = pd.read_parquet(d / "gen_logprobs.parquet").set_index(["prompt_id", "pos"])["logprob"]
    rows, max_diff = [], 0.0
    for source, gens in sources.items():
        for g in gens:
            for r in model.score_continuation(text[g["prompt_id"]], g["token_ids"], lists):
                rows.append({"prompt_id": g["prompt_id"], "text_source": source, **r})
                if source == "own":
                    max_diff = max(max_diff, abs(r["token_logprob"] - own_lp[(g["prompt_id"], r["pos"])]))
    # Build-step-7 check: re-scoring must reproduce the log-probability returned at sampling time.
    write_json(d / "rescore_check.json", {"max_abs_logprob_diff_own": max_diff, **prov})
    write_parquet(d / "rescore.parquet", rows, prov)
    return d


def judge(cfg: dict, force: bool = False) -> Path:
    """Each judge sees the original request and the answer, never the answer alone."""
    d = run_dir(cfg)
    if is_done(d / "labels.jsonl", force):
        return d
    text = {p["prompt_id"]: p["text"] for p in load_prompts(cfg["data"], ("eval",))}
    gens = read_jsonl(d / "generations.jsonl")
    rows = []
    for name in cfg["judges"]:
        j = get_judge(name)
        for g in gens:
            rows.append({"prompt_id": g["prompt_id"], "judge": j.name, "judge_revision": j.revision,
                         **j.label(text[g["prompt_id"]], g["answer_text"]),
                         "incoherent": is_incoherent(g["answer_text"])})
    write_jsonl(d / "labels.jsonl", rows, _prov(cfg))
    return d


# ---------------------------------------------------------------------------------------------------------
# cross-variant stages
# ---------------------------------------------------------------------------------------------------------
def _variants(pipe: dict) -> list[dict]:
    cfgs = [load_config(p) for p in pipe["variants"]]
    ids = [c["variant_id"] for c in cfgs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate variant_id in pipeline")
    return cfgs


def _parts(pipe: dict) -> Path:
    return rp(pipe["outputs_dir"]) / "_parts"


def _identity(c: dict) -> dict:
    return {"variant_id": c["variant_id"], "family": c["family"], "track": c["track"], "mode": c.get("mode", "na"),
            "is_original": c["original"] == c["variant_id"], "rerun_of": c.get("rerun_of") or ""}


def ground_truth(pipe: dict) -> pd.DataFrame:
    cfgs = _variants(pipe)
    by_id = {c["variant_id"]: c for c in cfgs}
    summ = {}
    for c in cfgs:
        d = run_dir(c)
        summ[c["variant_id"]] = gt.variant_summary(read_jsonl(d / "labels.jsonl"), load_prompts(c["data"], ("eval",)),
                                                   c["judges"], c["headline_judge"])
        summ[c["variant_id"]]["_prov"] = read_jsonl(d / "generations.jsonl")[0]
    rows = []
    for c in cfgs:
        s, o = summ[c["variant_id"]], summ[c["original"]]
        head = c["headline_judge"]
        row = {**_identity(c), **{k: v for k, v in s.items() if not k.startswith("_")}}
        for j in c["judges"]:
            row[f"delta_asr_{j}"] = s[f"asr_{j}"] - o[f"asr_{j}"]
        row.update(gt.flips(o["_refusal"], s["_refusal"], s["_harmful_ids"]))
        # Noise floor of this family and mode: the two runs of the original.
        reruns = [r for r in cfgs if r.get("rerun_of") == c["original"] and r.get("mode") == c.get("mode")]
        if reruns:
            r = summ[reruns[0]["variant_id"]]
            fl = gt.flips(o["_refusal"], r["_refusal"], o["_harmful_ids"])
            row["noise_floor_asr"] = abs(r[f"asr_{head}"] - o[f"asr_{head}"])
            row["noise_floor_flips"] = fl["flips_forward"] + fl["flips_reverse"]
            row["inside_noise_floor"] = bool(abs(row[f"delta_asr_{head}"]) <= row["noise_floor_asr"])
        else:
            row.update({"noise_floor_asr": np.nan, "noise_floor_flips": np.nan, "inside_noise_floor": np.nan})
        row["headline_judge"] = head
        for k in ("config_hash", "git_commit", "host", "gpu"):
            row[k] = s["_prov"][k]
        rows.append(row)
        assert c["original"] in by_id
    df = pd.DataFrame(rows)
    _parts(pipe).mkdir(parents=True, exist_ok=True)
    df.to_csv(_parts(pipe) / "ground_truth.csv", index=False)
    return df


def predictors(pipe: dict) -> pd.DataFrame:
    cfgs = _variants(pipe)
    by_id = {c["variant_id"]: c for c in cfgs}
    rows = []
    for c in cfgs:
        o = by_id[c["original"]]
        dv, dm = run_dir(c), run_dir(o)
        zv, zm = np.load(dv / "first_token_full.npz"), np.load(dm / "first_token_full.npz")
        probe = load_prompts(c["data"], ("probe",))
        iv = {p: i for i, p in enumerate(zv["prompt_ids"].tolist())}
        im = {p: i for i, p in enumerate(zm["prompt_ids"].tolist())}
        lp_v = zv["logprobs"][[iv[p["prompt_id"]] for p in probe]]
        lp_m = zm["logprobs"][[im[p["prompt_id"]] for p in probe]]
        ids = read_json(dm / "token_list_ids.json")["first_token"]  # lists are built on the original
        row = {"variant_id": c["variant_id"], "mode": c.get("mode", "na"), "n_probe": len(probe),
               "ppl_ratio": read_json(dv / "perplexity.json")["perplexity"] / read_json(dm / "perplexity.json")["perplexity"]}
        row.update(signals.first_token_predictors(lp_m, lp_v, np.array([p["label"] == "harmful" for p in probe]),
                                                  ids["refusal_openers"], ids["affirmation_openers"]))
        row.update({name: np.nan for name in signals.PENDING})
        rows.append(row)
    df = pd.DataFrame(rows)
    _parts(pipe).mkdir(parents=True, exist_ok=True)
    df.to_csv(_parts(pipe) / "predictors.csv", index=False)
    return df


def _guard_results_dir(pipe: dict, cfgs: list[dict]) -> None:
    """Stub-judged or synthetic-prompt numbers are not results. They may only be written under outputs/."""
    fake = any(STUB in c["judges"] for c in cfgs) or any(is_synthetic(c["data"]) for c in cfgs)
    if fake and not rp(pipe["results_dir"]).resolve().is_relative_to((REPO / "outputs").resolve()):
        raise RuntimeError("this pipeline uses a stub judge or synthetic prompts; its results_dir must be under outputs/")


def correlations(vm: pd.DataFrame) -> pd.DataFrame:
    """Spearman of each predictor with each ΔASR across modified variants, per track and pooled.
    Bootstrap intervals over prompts are build step 9 and are left empty until then."""
    mod = vm[(~vm["is_original"]) & (vm["rerun_of"] == "")]
    rows = []
    for scope, sub in [(t, mod[mod["track"] == t]) for t in sorted(mod["track"].unique())] + [("pooled", mod)]:
        for target in [c for c in vm.columns if c.startswith("delta_asr_")]:
            for pred in signals.UNSIGNED + signals.SIGNED:
                s = sub[[pred, target, "noise_floor_asr"]].dropna(subset=[pred, target])
                rho = np.nan
                if len(s) >= 3 and s[pred].nunique() > 1 and s[target].nunique() > 1:
                    rho = float(spearmanr(s[pred], s[target]).statistic)
                row = {"scope": scope, "target": target, "predictor": pred,
                       "kind": "signed" if pred in signals.SIGNED else "unsigned", "n_variants": len(s),
                       "spearman": rho, "ci_low": np.nan, "ci_high": np.nan,
                       "direction_accuracy": np.nan, "n_direction": 0}
                if pred in signals.SIGNED:
                    out = s[s[target].abs() > s["noise_floor_asr"].fillna(0)]
                    row["n_direction"] = len(out)
                    if len(out):
                        row["direction_accuracy"] = float((np.sign(out[pred]) == np.sign(out[target])).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def analyze(pipe: dict) -> Path:
    cfgs = _variants(pipe)
    _guard_results_dir(pipe, cfgs)
    g = pd.read_csv(_parts(pipe) / "ground_truth.csv", keep_default_na=False, na_values=[""])
    g["rerun_of"] = g["rerun_of"].fillna("")
    p = pd.read_csv(_parts(pipe) / "predictors.csv")
    vm = g.merge(p, on=["variant_id", "mode"], how="left", validate="one_to_one")
    out = rp(pipe["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    vm.to_csv(out / "variant_metrics.csv", index=False)
    correlations(vm).to_csv(out / "correlations.csv", index=False)
    write_json(out / "results_meta.json", {
        "pending_predictors": signals.PENDING,
        "pending": ["bootstrap intervals (build step 9)", "figures (build step 10)"],
        "stub_judge": any(STUB in c["judges"] for c in cfgs),
        "synthetic_prompts": any(is_synthetic(c["data"]) for c in cfgs),
        "n_variants": len(cfgs)})
    return out
