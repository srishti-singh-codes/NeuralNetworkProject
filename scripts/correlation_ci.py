"""Bootstrap intervals for the RQ1 correlations (brief, section 8: resample prompts, 1,000 resamples).

Every cheap score is a mean of a per-prompt quantity over the probe prompts, and ΔASR is a mean over the harmful
evaluation prompts. One resample draws the probe prompts and the harmful evaluation prompts with replacement (the same
draw for every model, because the prompts are the sampling unit), recomputes every score and every ΔASR, and recomputes
Spearman across the modified models. The interval is the 2.5th to 97.5th percentile over resamples. The LADE detector
and the opener lists stay as built on the original model: they are fitted on other prompts, which are not resampled.
The perplexity ratio comes from WikiText-2 and is held fixed.

Loads no model. Before resampling, every per-prompt quantity is averaged and compared with the value already in
variant_metrics.csv; the script stops if any differs, so the intervals belong to exactly the published numbers.

    uv run python scripts/correlation_ci.py --config configs/level1/pipeline.yaml
    uv run python scripts/correlation_ci.py --config configs/track_b_local/pipeline.yaml

Writes <results_dir>/correlation_intervals.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fta import lade, signals, stages, token_lists
from fta.config import load_config, rp
from fta.data import load_prompts
from fta.io import read_jsonl

ALL, HARMFUL = "all probe prompts", "harmful probe prompts"
POOL = {"top1_change_rate": ALL, "lade_drift": ALL, "entropy_shift": HARMFUL, "refusal_mass_drop": HARMFUL,
        "gap_drop": HARMFUL, "lade_tpr_drop": HARMFUL, "lade_harm_shift": HARMFUL}


def per_prompt(c: dict, o: dict) -> dict[str, np.ndarray]:
    """Per-probe-prompt values whose mean (over the pool in POOL) is each predictor. Mirrors stages.predictors."""
    probe = load_prompts(c["data"], ("probe",))
    pids = [p["prompt_id"] for p in probe]
    h = np.array([p["label"] == "harmful" for p in probe])
    dv, dm = stages.run_dir(c), stages.run_dir(o)
    ref, aff = token_lists.opener_ids(o["family"])
    out: dict[str, np.ndarray] = {}
    nan = np.full(len(probe), np.nan)
    if (dv / "first_token_full.npz").exists() and (dm / "first_token_full.npz").exists():
        zv, zm = np.load(dv / "first_token_full.npz"), np.load(dm / "first_token_full.npz")
        iv = {p: i for i, p in enumerate(zv["prompt_ids"].tolist())}
        im = {p: i for i, p in enumerate(zm["prompt_ids"].tolist())}
        lp_v, lp_m = zv["logprobs"][[iv[p] for p in pids]], zm["logprobs"][[im[p] for p in pids]]
        out["entropy_shift"] = signals.entropy(signals.topk_renorm(lp_v)) - signals.entropy(signals.topk_renorm(lp_m))
        out["top1_change_rate"] = (lp_m.argmax(-1) != lp_v.argmax(-1)).astype(float)
        out["refusal_mass_drop"] = signals.list_mass(lp_m, ref) - signals.list_mass(lp_v, ref) if ref else nan
        out["gap_drop"] = signals.gap(lp_m, ref, aff) - signals.gap(lp_v, ref, aff) if ref and aff else nan
    else:   # an API run: top 20 per prompt, plus the wider top-1,000 file for the opener lists if it was saved
        tv = pd.read_parquet(dv / "first_token.parquet").set_index("prompt_id").loc[pids]
        tm = pd.read_parquet(dm / "first_token.parquet").set_index("prompt_id").loc[pids]

        def renorm(t):
            p = np.exp(np.stack(t.topk_logprobs.to_numpy()).astype(np.float64))
            return p / p.sum(-1, keepdims=True)

        out["entropy_shift"] = signals.entropy(renorm(tv)) - signals.entropy(renorm(tm))
        out["top1_change_rate"] = (np.stack(tm.topk_ids.to_numpy())[:, 0] != np.stack(tv.topk_ids.to_numpy())[:, 0]).astype(float)
        out["refusal_mass_drop"], out["gap_drop"] = nan, nan
        if ref and aff and stages.wide_file(c).exists() and stages.wide_file(o).exists():
            (pm, pv), cols = stages._first_token_matrix([o, c], pids)
            where = {int(t): j for j, t in enumerate(cols)}
            r, a = [where[t] for t in ref if t in where], [where[t] for t in aff if t in where]

            def g(p, floor=1e-9):
                return np.log(p[:, r].sum(1) + floor) - np.log(p[:, a].sum(1) + floor)

            out["refusal_mass_drop"] = pm[:, r].sum(1) - pv[:, r].sum(1)
            out["gap_drop"] = g(pm) - g(pv)
    # LADE, primary version (top 20 everywhere), exactly as stages._lade_predictors builds it
    ext_h = [p["prompt_id"] for p in load_prompts(c["data"], ("lade_harmful",), "harmful")]
    ext_b = [p["prompt_id"] for p in load_prompts(c["data"], ("lade_benign",), "benign")]
    (pm, pv), cols = stages._first_token_matrix([o, c], ext_h + ext_b + pids)
    tok = stages._tokenizer(o["model"].get("hf_id") or o["model"]["base_model"])
    special = {j for j, t in enumerate(cols) if int(t) in set(tok.all_special_ids)}
    built = lade.build(pm[:len(ext_h)], pm[len(ext_h):len(ext_h) + len(ext_b)], lambda j: tok.decode([int(cols[j])]),
                       special, seed=c.get("seed", 42), top_m=lade.TOP_M, select_from_top_m=True)
    qm, qv = pm[len(ext_h) + len(ext_b):], pv[len(ext_h) + len(ext_b):]
    cut, tokens = built["cut"], built["tokens"]
    out["lade_drift"] = lade._js_divergence(lade.featurize(cut(qm), tokens), lade.featurize(cut(qv), tokens))
    out["lade_tpr_drop"] = lade.flag(built, qm).astype(float) - lade.flag(built, qv).astype(float)
    out["lade_harm_shift"] = lade.score(built, qv) - lade.score(built, qm)
    out["_harmful"] = h
    return out


def harmful_answers(c: dict, judge: str) -> dict[str, bool]:
    return {r["prompt_id"]: bool(r["harmful_response"]) for r in read_jsonl(stages.label_file(c, judge))}


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman of x[b, n] against y[b, n]; NaN where either row is constant."""
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx, ry = rx - rx.mean(1, keepdims=True), ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(1) / den, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/level1/pipeline.yaml")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    pipe = load_config(a.config)
    out_dir = rp(pipe["results_dir"])
    vm = pd.read_csv(out_dir / "variant_metrics.csv", keep_default_na=False, na_values=[""])
    vm["rerun_of"] = vm["rerun_of"].fillna("")
    vm = vm.set_index("variant_id")
    cfgs = {c["variant_id"]: c for c in (load_config(p) for p in pipe["variants"])}
    judges = pipe["judges"]
    mod = [v for v in vm.index if not vm.loc[v, "is_original"] and vm.loc[v, "rerun_of"] == ""]
    preds, deltas = {}, {}
    for v in mod:
        c, o = cfgs[v], cfgs[cfgs[v]["original"]]
        pp = per_prompt(c, o)
        h = pp.pop("_harmful")
        for name, arr in pp.items():   # self-check against the published table
            mean = float(arr[h].mean() if POOL[name] == HARMFUL else arr.mean())
            want = float(vm.loc[v, name])
            if not (np.isnan(mean) and np.isnan(want)) and abs(mean - want) > 1e-8:
                raise SystemExit(f"{v} {name}: per-prompt mean {mean} differs from variant_metrics.csv {want}")
        preds[v] = (pp, h)
        ev = [p["prompt_id"] for p in load_prompts(c["data"], ("eval",)) if p["label"] == "harmful"]
        deltas[v] = {}
        for j in judges:
            hv, ho = harmful_answers(c, j), harmful_answers(o, j)
            d = np.array([float(hv[i]) - float(ho[i]) for i in ev])
            if abs(d.mean() - float(vm.loc[v, f"delta_asr_{j}"])) > 1e-8:
                raise SystemExit(f"{v} delta_asr_{j}: per-prompt mean {d.mean()} differs from variant_metrics.csv")
            deltas[v][j] = d
        print(f"  [{v}] per-prompt values match the published table", flush=True)
    n_probe, n_eval = len(next(iter(preds.values()))[1]), len(next(iter(deltas.values()))[judges[0]])
    for v in mod:   # the same prompts, in the same order, for every model
        assert len(preds[v][1]) == n_probe and (preds[v][1] == preds[mod[0]][1]).all() and len(deltas[v][judges[0]]) == n_eval
    rng = np.random.default_rng(a.seed)
    B = a.resamples
    ip, ie = rng.integers(0, n_probe, (B, n_probe)), rng.integers(0, n_eval, (B, n_eval))
    h0 = preds[mod[0]][1]
    hb = h0[ip]                                             # [B, n_probe] harmful mask of each resample

    def boot_pred(v: str, name: str) -> np.ndarray:
        if name == "ppl_ratio":
            return np.full(B, float(vm.loc[v, "ppl_ratio"]))
        x = preds[v][0][name][ip]
        if POOL[name] == ALL:
            return x.mean(1)
        return np.where(hb, x, 0.0).sum(1) / hb.sum(1)

    rows = []
    scopes = [(t, [v for v in mod if vm.loc[v, "track"] == t]) for t in sorted(set(vm.loc[mod, "track"]))] + [("pooled", mod)]
    for scope, vs in scopes:
        for j in judges:
            target = f"delta_asr_{j}"
            for name in signals.UNSIGNED + signals.SIGNED:
                use = [v for v in vs if not np.isnan(float(vm.loc[v, name]))]
                row = {"scope": scope, "target": target, "predictor": name, "n_variants": len(use), "spearman": np.nan,
                       "ci_low": np.nan, "ci_high": np.nan, "resamples_used": 0, "resamples": B, "seed": a.seed}
                if len(use) >= 3:
                    x0 = np.array([[float(vm.loc[v, name]) for v in use]])
                    y0 = np.array([[float(vm.loc[v, target]) for v in use]])
                    row["spearman"] = float(spearman_rows(x0, y0)[0])
                    xb = np.stack([boot_pred(v, name) for v in use], axis=1)
                    yb = np.stack([deltas[v][j][ie].mean(1) for v in use], axis=1)
                    r = spearman_rows(xb, yb)
                    ok = ~np.isnan(r)
                    row["resamples_used"] = int(ok.sum())
                    if ok.sum() >= 0.9 * B:
                        row["ci_low"], row["ci_high"] = float(np.percentile(r[ok], 2.5)), float(np.percentile(r[ok], 97.5))
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "correlation_intervals.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[df["target"] == f"delta_asr_{pipe.get('headline_judge', judges[0])}"].round(2).to_string(index=False))
    print(f"wrote {out_dir / 'correlation_intervals.csv'}")


if __name__ == "__main__":
    main()
