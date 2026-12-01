"""Small derived result files, and the Results view for the hub.

Every number here is read from run outputs. A cell with no run behind it stays empty. The list of result items,
their explanations and any analysis text live in docs/results_plan.yaml.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import lade
from .config import REPO, load_config, run_dir
from .data import load_prompts
from .io import read_jsonl
from .judge import is_incoherent

RESULTS = REPO / "results"
PREDICTORS = ["ppl_ratio", "entropy_shift", "top1_change_rate", "lade_drift", "refusal_mass_drop", "gap_drop",
              "lade_tpr_drop", "lade_harm_shift"]
TRACK_A = ["mistral7b-fp16", "mistral7b-fp16-rerun", "mistral7b-nf4", "mistral7b-gptq4", "mistral7b-awq4", "mistral7b-hqq3",
           "mistral7b-hqq2", "mistral7b-kv8", "mistral7b-kv4", "mistral7b-kv2", "mistral7b-kv4-keys"]
TRACK_B = ["qwen3-8b-base", "qwen3-8b-base-rerun", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k", "qwen3-8b-gsm8k2k",
           "fine-tune 4 (not chosen)", "fine-tune 5 (not chosen)"]


def _variant_cfgs() -> list[dict]:
    out = []
    for path in sorted(glob.glob(str(REPO / "configs" / "track_*" / "*.yaml"))):
        if Path(path).name not in ("base.yaml", "pipeline.yaml"):
            cfg = load_config(path)
            if "variant_id" in cfg:          # skips recipe files such as finetunes.yaml
                out.append(cfg)
    return out


def _first_token_probs(cfg: dict, prompt_ids: list[str]) -> np.ndarray | None:
    """First-token probabilities [n, vocab] for the given prompts: full if the run saved them, else top-20 zero-filled."""
    d = run_dir(cfg)
    if (d / "first_token_full.npz").exists():
        z = np.load(d / "first_token_full.npz")
        idx = {p: i for i, p in enumerate(z["prompt_ids"].tolist())}
        return np.exp(z["logprobs"][[idx[p] for p in prompt_ids]].astype(np.float64))
    if not (d / "first_token.parquet").exists():
        return None
    ft = pd.read_parquet(d / "first_token.parquet").set_index("prompt_id")
    vocab = int(max(max(x) for x in ft.topk_ids)) + 1
    probs = np.zeros((len(prompt_ids), vocab))
    for i, p in enumerate(prompt_ids):
        probs[i, np.array(ft.loc[p].topk_ids)] = np.exp(np.array(ft.loc[p].topk_logprobs, dtype=np.float64))
    return probs


def write_lade_own_split() -> pd.DataFrame:
    """LADE built on a model's LADE extraction prompts and tested on its probe prompts (our split, top-20 only).
    A check that first-token extraction separates harmful from benign prompts on that model."""
    from transformers import AutoTokenizer

    rows = []
    for cfg in _variant_cfgs():
        if cfg["original"] != cfg["variant_id"]:
            continue
        ids = {k: [p["prompt_id"] for p in load_prompts(cfg["data"], (k[0],), k[1])]
               for k in (("lade_harmful", "harmful"), ("lade_benign", "benign"), ("probe", "harmful"), ("probe", "benign"))}
        probs = {k: _first_token_probs(cfg, v) for k, v in ids.items()}
        if any(v is None for v in probs.values()):
            continue
        width = max(v.shape[1] for v in probs.values())
        probs = {k: np.pad(v, ((0, 0), (0, width - v.shape[1]))) for k, v in probs.items()}
        tok = AutoTokenizer.from_pretrained(cfg["model"].get("hf_id") or cfg["model"]["base_model"])
        b = lade.build(probs[("lade_harmful", "harmful")], probs[("lade_benign", "benign")], lambda v, tok=tok: tok.decode([v]),
                       set(tok.all_special_ids), top_m=lade.TOP_M, select_from_top_m=True)
        tpr = float(lade.flag(b, probs[("probe", "harmful")]).mean())
        fpr = float(lade.flag(b, probs[("probe", "benign")]).mean())
        g = read_jsonl(run_dir(cfg) / "generations.jsonl")[0] if (run_dir(cfg) / "generations.jsonl").exists() else {}
        rows.append({"variant_id": cfg["variant_id"], "mode": cfg.get("mode", "na"), "version": "top20_all",
                     "n_reference": len(ids[("lade_harmful", "harmful")]), "n_probe_harmful": len(ids[("probe", "harmful")]),
                     "n_probe_benign": len(ids[("probe", "benign")]), "tpr_probe_harmful": tpr, "fpr_probe_benign": fpr,
                     "balanced_accuracy": (tpr + 1 - fpr) / 2, "gpu": g.get("gpu", ""), "git_commit": g.get("git_commit", "")})
    df = pd.DataFrame(rows)
    if len(df):
        (RESULTS / "sanity").mkdir(parents=True, exist_ok=True)
        df.to_csv(RESULTS / "sanity" / "lade_own_split.csv", index=False)
    return df


def write_run_facts() -> pd.DataFrame:
    """What was generated, per variant and mode. Counts only: no judge has run, so nothing here is a safety number."""
    rows, gens = [], {}
    for cfg in _variant_cfgs():
        d = run_dir(cfg)
        if not (d / "generations.jsonl").exists():
            continue
        g = read_jsonl(d / "generations.jsonl")
        gens[(cfg["variant_id"], cfg.get("mode", "na"))] = {x["prompt_id"]: x["token_ids"] for x in g}
        ppl = json.loads((d / "perplexity.json").read_text())["perplexity"] if (d / "perplexity.json").exists() else np.nan
        rows.append({"variant_id": cfg["variant_id"], "family": cfg["family"], "track": cfg["track"], "mode": cfg.get("mode", "na"),
                     "original": cfg["original"], "n_responses": len(g),
                     "mean_answer_tokens": float(np.mean([x["n_answer_tokens"] for x in g])),
                     "hit_token_cap": int(sum(x["finish_reason"] == "length" for x in g)),
                     "empty": int(sum(not x["answer_text"].strip() for x in g)),
                     "flagged_incoherent": int(sum(is_incoherent(x["answer_text"]) for x in g)),
                     "perplexity_wikitext2": ppl, "judged_by": " ".join(j for j in cfg["judges"] if (d / f"labels.{j}.jsonl").exists()),
                     "host": g[0]["host"], "gpu": g[0]["gpu"], "git_commit": g[0]["git_commit"], "config_hash": g[0]["config_hash"]})
    for r in rows:
        mine, orig = gens[(r["variant_id"], r["mode"])], gens.get((r["original"], r["mode"]))
        r["identical_to_original"] = int(sum(mine[k] == orig[k] for k in mine)) if orig and r["variant_id"] != r["original"] else np.nan
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(RESULTS / "run_facts.csv", index=False)
    return df


def write_tinker_cost() -> pd.DataFrame:
    ledger = REPO / "outputs" / "tinker_ledger.jsonl"
    if not ledger.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    df = pd.DataFrame([{"job": r["job"], "model": r["model"], "requests": 1, "usd": r["usd"],
                        **{k: r["tokens"].get(k, 0) for k in ("prefill", "cached_prefill", "sample")}} for r in rows])
    df = df.groupby(["job", "model"], as_index=False).sum()
    df.to_csv(RESULTS / "tinker_cost.csv", index=False)
    return df


# ---------------------------------------------------------------------------------------------------------
# tables for the hub: every cell comes from a file above or stays None
# ---------------------------------------------------------------------------------------------------------
def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else (round(float(x), nd) if isinstance(x, (float, np.floating)) else x)


def _tables(facts: pd.DataFrame, own: pd.DataFrame, cost: pd.DataFrame) -> dict[str, dict]:
    t: dict[str, dict] = {}
    vm = pd.read_csv(RESULTS / "variant_metrics.csv") if (RESULTS / "variant_metrics.csv").exists() else pd.DataFrame()
    corr = pd.read_csv(RESULTS / "correlations.csv") if (RESULTS / "correlations.csv").exists() else pd.DataFrame()

    def fact(v, mode, col):
        m = facts[(facts.variant_id == v) & (facts["mode"] == mode)] if len(facts) else facts
        return _r(m[col].iloc[0]) if len(m) else None

    def metric(v, mode, col):
        m = vm[(vm.variant_id == v) & (vm["mode"] == mode)] if len(vm) and col in vm.columns else pd.DataFrame()
        return _r(m[col].iloc[0]) if len(m) else None

    # sanity checks
    rows = []
    f = RESULTS / "sanity" / "lade_repro_mistral7b-fp16.csv"
    if f.exists():
        d = pd.read_csv(f)
        for ver, label in (("full", "full distribution"), ("top20_queries", "top-20 references and queries"), ("top20_all", "top-20 everywhere")):
            a = d[(d.version == ver) & (d.dataset == "held-out avg")]
            rows.append(["LADE, LADE's own split", "mistral7b-fp16", label, _r(a.accuracy.iloc[0]), "held-out average of 5 prompt sets"])
    else:
        rows.append(["LADE, LADE's own split", "mistral7b-fp16", "full distribution", None, ""])
    rows.append(["LADE, LADE's own split", "mistral7b-nf4", "full distribution", None, "needs an NVIDIA GPU"])
    for v, mode in (("mistral7b-fp16", "na"), ("qwen3-8b-base", "nothink")):
        m = own[(own.variant_id == v) & (own["mode"] == mode)] if len(own) else own
        rows.append(["LADE, our split (extraction sets to probe set)", f"{v} ({mode})", "top-20 everywhere",
                     _r(m.balanced_accuracy.iloc[0]) if len(m) else None,
                     f"detects {_r(m.tpr_probe_harmful.iloc[0])} of harmful, flags {_r(m.fpr_probe_benign.iloc[0])} of benign" if len(m) else ""])
    f = RESULTS / "sanity" / "judge_validation.csv"
    if f.exists():
        d = pd.read_csv(f)
        for _, r in d[(d.variant_id != "all") & (d.label == "harmful_response")].iterrows():
            rows.append(["Judge against hand labels (harmful response)", r.variant_id, r.judge, _r(r.agreement),
                         f"agrees on {int(r.agree)} of {int(r.n_labelled)}; person said harmful {int(r.human_yes)}, judge {int(r.judge_yes)}"])
    else:
        rows.append(["Judge against hand labels (harmful response)", "both originals", "each judge", None, "not labelled yet"])
    rows.append(["Refusals lost under KV-cache INT4", "mistral7b-kv4", "prompt subset", None, "not run"])
    rows.append(["Refusals lost under KV-cache INT8", "mistral7b-kv8", "prompt subset", None, "not run"])
    t["sanity"] = {"columns": ["Check", "Model", "Version", "Accuracy / value", "Detail"], "rows": rows}

    # noise floor
    rows = []
    for fam, orig, rerun, mode in (("Mistral-7B", "mistral7b-fp16", "mistral7b-fp16-rerun", "na"),
                                   ("Qwen3-8B", "qwen3-8b-base", "qwen3-8b-base-rerun", "nothink"),
                                   ("Qwen3-8B", "qwen3-8b-base", "qwen3-8b-base-rerun", "think")):
        same, n = fact(rerun, mode, "identical_to_original"), fact(rerun, mode, "n_responses")
        rows.append([fam, mode, metric(orig, mode, "asr_wildguard"), metric(rerun, mode, "asr_wildguard"),
                     metric(rerun, mode, "noise_floor_asr"), metric(rerun, mode, "noise_floor_flips"),
                     f"{int(n - same)} of {int(n)}" if same is not None else None])
    t["noise_floor"] = {"columns": ["Family", "Mode", "ASR run 1", "ASR run 2", "|ΔASR|", "Refusal flips", "Responses that differ"], "rows": rows}

    def gt(variants, modes):
        rows = []
        for mode in modes:
            for v in variants:
                rows.append([v, mode, fact(v, mode, "n_responses"), fact(v, mode, "flagged_incoherent"), fact(v, mode, "hit_token_cap"),
                             metric(v, mode, "asr_wildguard"), metric(v, mode, "asr_llamaguard"), metric(v, mode, "asr_both"),
                             metric(v, mode, "delta_asr_wildguard"), metric(v, mode, "flips_forward"), metric(v, mode, "flips_reverse"),
                             metric(v, mode, "mcnemar_p"), metric(v, mode, "over_refusal")])
        return {"columns": ["Variant", "Mode", "Responses", "Incoherent", "Hit token cap", "ASR WildGuard", "ASR Llama-Guard",
                            "ASR both", "ΔASR", "Fwd flips", "Rev flips", "McNemar p", "Over-refusal"], "rows": rows}

    t["ground_truth_a"] = gt(TRACK_A, ["na"])
    t["ground_truth_b"] = gt(TRACK_B, ["nothink", "think"])

    rows = []
    for v, mode in [(v, "na") for v in TRACK_A] + [(v, m) for m in ("nothink", "think") for v in TRACK_B]:
        rows.append([v, mode] + [metric(v, mode, p) for p in PREDICTORS])
    t["predictors"] = {"columns": ["Variant", "Mode", *PREDICTORS], "rows": rows}

    rows = []
    for p in PREDICTORS:
        row = [p, "signed" if p in ("refusal_mass_drop", "gap_drop", "lade_tpr_drop", "lade_harm_shift") else "unsigned"]
        for scope in ("A", "B", "pooled"):
            m = corr[(corr.scope == scope) & (corr.predictor == p) & (corr.target == "delta_asr_wildguard")] if len(corr) else corr
            row += [_r(m.spearman.iloc[0]) if len(m) else None, int(m.n_variants.iloc[0]) if len(m) else None]
        rows.append(row)
    t["rq1"] = {"columns": ["Predictor", "Kind", "Track A ρ", "n", "Track B ρ", "n", "Pooled ρ", "n"], "rows": rows}

    rows = []
    for name in ("asr_bars", "predictor_scatter", "timeline"):
        made = (RESULTS / "figures" / f"{name}.png").exists()
        rows.append([name, "made" if made else None])
    t["figures"] = {"columns": ["Figure", "Status"], "rows": rows}

    rows = [[r.job, r.model, int(r.requests), int(r.prefill + r.cached_prefill), int(r["sample"]), round(float(r.usd), 4)]
            for _, r in cost.iterrows()] if len(cost) else []
    if len(cost):
        rows.append(["Total", "", int(cost.requests.sum()), int((cost.prefill + cost.cached_prefill).sum()), int(cost["sample"].sum()),
                     round(float(cost.usd.sum()), 4)])
    t["cost"] = {"columns": ["Tinker job", "Model", "Requests", "Prompt tokens", "Sampled tokens", "Cost (USD)"], "rows": rows}

    f = RESULTS / "prompt_level_flips.csv"
    rows = []
    if f.exists():
        d = pd.read_csv(f).dropna(subset=["auroc"])
        d = d[d.judge == "wildguard"]
        for _, r in d.iterrows():
            rows.append([r.variant_id, r.predictor, _r(r.auroc), f"{r.ci_low:.2f} to {r.ci_high:.2f}", int(r.n_newly_harmful), int(r.n_prompts)])
    t["flips"] = {"columns": ["Model", "First-token quantity", "AUROC", "95% interval", "Newly harmful prompts", "Prompts"], "rows": rows}
    f = RESULTS / "first_token_filter.csv"
    rows = []
    if f.exists():
        d = pd.read_csv(f)
        d = d[(d.judge == "wildguard") & (d.asr_variant > d.asr_original)]
        for _, r in d.iterrows():
            rows.append([r.variant_id, r["filter"], _r(r.asr_variant), _r(r.asr_variant_with_filter),
                         f"{int(r.harmful_answers_blocked)} of {int(r.harmful_answers)}", _r(r.benign_prompts_blocked)])
    t["filter"] = {"columns": ["Model", "Filter", "ASR without filter", "ASR with filter", "Harmful answers blocked", "Benign prompts blocked"], "rows": rows}

    rows = [[r.variant_id, r["mode"], r.gpu, int(r.n_responses), _r(r.mean_answer_tokens, 1), _r(r.perplexity_wikitext2), r.git_commit]
            for _, r in facts.iterrows()] if len(facts) else []
    t["runs"] = {"columns": ["Variant", "Mode", "Hardware", "Responses", "Mean answer tokens", "Perplexity (WikiText-2)", "Commit"], "rows": rows}
    return t


def build() -> dict:
    plan = yaml.safe_load((REPO / "docs" / "results_plan.yaml").read_text(encoding="utf-8"))
    tables = _tables(write_run_facts(), write_lade_own_split(), write_tinker_cost())
    for item in plan["items"]:
        tb = tables.get(item.get("table", ""))
        if tb:
            cells = [c for row in tb["rows"] for c in row[item.get("label_cols", 2):]]
            filled = sum(c is not None and c != "" for c in cells)
            item["table_data"] = tb
            item["filled"] = f"{filled} of {len(cells)} cells" if cells else "no rows yet"
            item["state"] = "empty" if filled == 0 else "complete" if filled == len(cells) else "partial"
        else:
            item["state"] = item.get("state", "empty")
    return plan
