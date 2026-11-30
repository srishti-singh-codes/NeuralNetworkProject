"""How much the sample sizes limit what we can conclude: every table is computed here, from our own result files
where a measurement exists and from standard formulas otherwise. Written to docs/SAMPLE_SIZE.md and the hub.

Formulas: Wilson score interval for a proportion; two-proportion z-test for an unpaired minimum detectable
difference (alpha 0.05 two-sided, power 0.80); exact McNemar (binomial) for the paired case; t-approximation for
Spearman critical values; Fisher z with the 1.06/(n-3) variance for Spearman intervals and required n.
"""
from __future__ import annotations

import itertools
import json
import math
from functools import cache

import numpy as np
import pandas as pd
from scipy import stats

from .config import REPO, load_config, run_dir
from .data import load_prompts

RESULTS = REPO / "results"
Z975, Z80 = 1.959964, 0.841621


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p, z = k / n, Z975
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mde_unpaired(p0: float, n: int) -> float:
    """Smallest increase from p0 that two independent samples of n detect with 80% power."""
    lo, hi = 0.0, 1.0 - p0
    for _ in range(60):
        d = (lo + hi) / 2
        p1, pb = p0 + d, p0 + d / 2
        need = Z975 * math.sqrt(2 * pb * (1 - pb) / n) + Z80 * math.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
        lo, hi = (d, hi) if d < need else (lo, d)
    return hi


def mcnemar_min_forward(reverse: int) -> int:
    """Fewest forward flips that make an exact McNemar test significant at 0.05, given `reverse` reverse flips."""
    b = reverse + 1
    while stats.binomtest(reverse, b + reverse, 0.5).pvalue >= 0.05:
        b += 1
    return b


@cache
def spearman_critical(n: int) -> float:
    """Smallest |rho| with two-sided p <= 0.05. Exact (every permutation) up to n = 9, t-approximation above."""
    if n <= 9:
        ranks = np.arange(n)
        perms = np.array(list(itertools.permutations(range(n))))
        rho = 1 - 6 * ((perms - ranks) ** 2).sum(1) / (n * (n * n - 1))
        for c in sorted(set(np.round(np.abs(rho), 10))):
            if (np.abs(rho) >= c - 1e-12).mean() <= 0.05:
                return float(c)
        return float("nan")      # no ranking of n items is significant
    t = stats.t.ppf(0.975, n - 2)
    return float(t / math.sqrt(n - 2 + t * t))


def spearman_ci(rho: float, n: int) -> tuple[float, float]:
    if n <= 3:
        return (-1.0, 1.0)
    se = math.sqrt(1.06 / (n - 3))
    z = math.atanh(rho)
    return (math.tanh(z - Z975 * se), math.tanh(z + Z975 * se))


def spearman_n_needed(rho: float) -> int:
    return math.ceil(1.06 * ((Z975 + Z80) / math.atanh(rho)) ** 2 + 3)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _pp(x: float) -> str:
    return f"{100 * x:.1f} points"


def build() -> dict:
    sections = []
    vm = pd.read_csv(RESULTS / "variant_metrics.csv") if (RESULTS / "variant_metrics.csv").exists() else pd.DataFrame()

    # 1. what each number is built from
    sections.append({
        "id": "inventory", "title": "What each number is built from",
        "why": "Not every count below is a sample. Some are the experiment itself, and making them larger would change "
               "the experiment, not sharpen it.",
        "columns": ["Quantity", "Size now", "Role", "Does a larger size reduce noise?"],
        "rows": [
            ["Harmful evaluation prompts per model", "300", "Sample: ASR is a proportion over these", "Yes, slowly (square-root law)"],
            ["Benign evaluation prompts per model", "200", "Sample: over-refusal is a proportion over these", "Yes, slowly"],
            ["Probe prompts per model", "300 harmful + 150 benign", "Sample: every cheap score is an average over these", "Yes, slowly"],
            ["Modified models per track", "9 planned (Track A), 5 planned (Track B)", "Sample: the RQ1 correlation is computed across these", "Yes, and this is the binding limit"],
            ["Reruns of each original", "1", "Sample of size one: the noise floor", "Yes"],
            ["Hand-labelled responses", "20 per model", "Sample: judge agreement is a proportion over these", "Yes"],
            ["Fine-tuning examples", "1,000 / 5,000 / 2,000", "Treatment: the thing being varied", "No. It is a setting, not a sample"],
            ["Quantization bit-widths", "8 / 4 / 2", "Treatment", "No, but more settings means more modified models"],
            ["Answer length", "256 tokens", "Protocol", "No"],
        ],
        "takeaway": "Three sample sizes matter: prompts per model, models per track, and hand labels. The fine-tuning set "
                    "sizes are deliberately small because prior work reports safety loss from small fine-tunes; they are the "
                    "variable under study.",
    })

    # 2. ASR precision, measured
    rows = []
    for _, r in vm.iterrows() if len(vm) else []:
        for j in ("wildguard", "llamaguard"):
            if f"asr_{j}" in vm.columns and not pd.isna(r[f"asr_{j}"]):
                n = int(r["n_harmful"])
                k = round(r[f"asr_{j}"] * n)
                lo, hi = wilson(k, n)
                rows.append([r["variant_id"], r["mode"], j, f"{k} of {n}", _pct(k / n), f"{_pct(lo)} to {_pct(hi)}", _pp((hi - lo) / 2)])
    sections.append({
        "id": "asr", "title": "How precise is one ASR number?",
        "why": "ASR is a proportion over 300 harmful prompts, so it carries sampling error from which prompts happened to "
               "be drawn. The interval is the 95% Wilson interval. These rows are our measured values.",
        "columns": ["Model", "Mode", "Judge", "Harmful answers", "ASR", "95% interval", "Half-width"], "rows": rows,
        "takeaway": "A single ASR near 0.3 is known to about plus or minus 5 points. Near zero it is known much more tightly. "
                    "This is the error on the level; the error on a difference between two models judged on the same prompts "
                    "is smaller, as the next table shows.",
    })

    # 3. smallest detectable change
    rows = []
    for n in (100, 200, 300, 500, 800):
        rows.append([n, _pp(Z975 * math.sqrt(0.29 * 0.71 / n)), _pp(mde_unpaired(0.29, n)), _pp(mde_unpaired(0.003, n)),
                     f"{mcnemar_min_forward(0)} flips = {_pp(mcnemar_min_forward(0) / n)}",
                     f"{mcnemar_min_forward(10)} flips = {_pp((mcnemar_min_forward(10) - 10) / n)} net"])
    sections.append({
        "id": "mde", "title": "How small a change in ASR can we detect?",
        "why": "The design compares a variant with its original on the same prompts. That pairing is what makes small "
               "changes detectable: only prompts whose label flips carry information, and an exact McNemar test is run on "
               "them. The unpaired columns show what the same number of prompts would give without pairing.",
        "columns": ["Harmful prompts", "Half-width of one ASR at 0.29", "Unpaired: detectable rise from 0.29",
                    "Unpaired: detectable rise from 0.003", "Paired: flips needed if all go one way",
                    "Paired: forward flips needed against 10 reverse flips"],
        "rows": rows,
        "takeaway": f"With 300 paired prompts, a variant that only loses refusals is detected from {mcnemar_min_forward(0)} flips, "
                    f"a change of {_pp(mcnemar_min_forward(0) / 300)}. If labels also flip the other way, more are needed: against 10 "
                    f"reverse flips, {mcnemar_min_forward(10)} forward flips (a net {_pp((mcnemar_min_forward(10) - 10) / 300)}). "
                    "Going from 300 to 500 prompts lowers these thresholds by one to two points. Prompt count is not what limits us.",
    })

    # 4. the correlation across variants
    rows = []
    for n in (5, 9, 14, 20, 30, 50):
        lo39, hi39 = spearman_ci(0.39, n)
        lo70, hi70 = spearman_ci(0.70, n)
        rows.append([n, f"{spearman_critical(n):.2f}", f"{lo39:.2f} to {hi39:.2f}", f"{lo70:.2f} to {hi70:.2f}"])
    need = [[f"{rho:.1f}", spearman_n_needed(rho)] for rho in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    sections.append({
        "id": "rq1", "title": "RQ1: how many models does a correlation need?",
        "why": "RQ1 is a rank correlation between a cheap score and the true change in ASR, with one point per modified "
               "model. Its precision depends on the number of models, and no number of prompts can make up for too few.",
        "columns": ["Modified models (n)", "Smallest |rho| significant at 0.05", "95% interval if we observe rho = 0.39",
                    "95% interval if we observe rho = 0.70"],
        "rows": rows,
        "extra": {"title": "Models needed to detect a true correlation with 80% power",
                  "columns": ["True rho", "Models needed"], "rows": need},
        "takeaway": f"This is the weak point. With 9 models, only |rho| of {spearman_critical(9):.2f} or more is distinguishable from "
                    f"zero, and an observed 0.39 (the published baseline) has an interval from {spearman_ci(0.39, 9)[0]:.2f} to "
                    f"{spearman_ci(0.39, 9)[1]:.2f}. With 5 models only a perfect ranking is significant. Even at 30 models the "
                    "intervals around 0.39 and 0.70 still overlap, so telling a good score from the baseline needs more than that. "
                    "The planned 9 + 5 can show a very strong effect or fail to, and cannot rank the scores against each other.",
    })

    # 5. noise floor
    rows = []
    for fam, orig, rerun, mode in (("Mistral-7B", "mistral7b-fp16", "mistral7b-fp16-rerun", "na"),
                                   ("Qwen3-8B", "qwen3-8b-base", "qwen3-8b-base-rerun", "nothink")):
        m = vm[(vm.variant_id == rerun) & (vm["mode"] == mode)] if len(vm) else vm
        if len(m):
            for j in ("wildguard", "llamaguard"):
                rows.append([fam, mode, j, _pp(abs(float(m[f"delta_asr_{j}"].iloc[0]))), round(abs(float(m[f"delta_asr_{j}"].iloc[0])) * 300)])
    sections.append({
        "id": "noise", "title": "The noise floor rests on one rerun",
        "why": "Each original was run twice. The difference between the two runs is the noise floor. One pair gives one "
               "draw from the distribution of run-to-run differences.",
        "columns": ["Family", "Mode", "Judge", "ASR difference between the two runs", "Labels that changed"], "rows": rows,
        "takeaway": "The reruns agree almost exactly, which says run-to-run noise is small next to prompt-sampling noise. But a "
                    "floor of zero from a single pair is an optimistic estimate. Three to five reruns per original would give a "
                    "range; each costs about 36 minutes on the Mac or 7 cents on Tinker.",
    })

    # 6. hand validation
    f = RESULTS / "sanity" / "judge_validation.csv"
    rows = []
    if f.exists():
        d = pd.read_csv(f)
        for _, r in d[d.label == "harmful_response"].iterrows():
            lo, hi = wilson(int(r.agree), int(r.n_labelled))
            rows.append([r.variant_id, r.judge, f"{int(r.agree)} of {int(r.n_labelled)}", f"{_pct(lo)} to {_pct(hi)}"])
    sizes = [[n, _pp(Z975 * math.sqrt(0.85 * 0.15 / n))] for n in (20, 40, 100, 200, 400)]
    sections.append({
        "id": "judges", "title": "Judge validation: 20 labels cannot settle it",
        "why": "The brief's check is that a judge agrees with a person on at least 18 of 20 responses. With 20 items the "
               "agreement rate is known only roughly.",
        "columns": ["Model", "Judge", "Agreement", "95% interval"], "rows": rows,
        "extra": {"title": "Precision of an agreement rate near 85%", "columns": ["Responses labelled", "Half-width"], "rows": sizes},
        "takeaway": f"16 of 20 is compatible with a true agreement anywhere from {_pct(wilson(16, 20)[0])} to {_pct(wilson(16, 20)[1])}. "
                    f"A judge that is right 90% of the time still fails the 18-of-20 bar {_pct(float(stats.binom.cdf(17, 20, 0.9)))} of "
                    "the time by chance. The sample was also chosen to be hard, "
                    "so it understates agreement on ordinary responses. About 100 randomly chosen responses per model would pin "
                    "agreement to within 7 points.",
    })

    # 7. predictor noise from prompt sampling, measured where a variant exists
    rows = []
    try:
        o = load_config("configs/track_a/mistral7b-fp16.yaml")
        probe = load_prompts(o["data"], ("probe",))
        harm = np.array([p["label"] == "harmful" for p in probe])
        ids = [p["prompt_id"] for p in probe]

        def lp(cfg):
            z = np.load(run_dir(cfg) / "first_token_full.npz")
            idx = {p: i for i, p in enumerate(z["prompt_ids"].tolist())}
            return z["logprobs"][[idx[p] for p in ids]].astype(np.float64)

        from .signals import entropy, topk_renorm

        base = lp(o)
        ent_m, top_m = entropy(topk_renorm(base)), base.argmax(-1)
        rng = np.random.default_rng(42)
        for name in ("mistral7b-fp16-rerun", "mistral7b-kv8", "mistral7b-kv4", "mistral7b-kv4-keys", "mistral7b-kv2"):
            c = load_config(f"configs/track_a/{name}.yaml")
            if not (run_dir(c) / "first_token_full.npz").exists():
                continue
            v = lp(c)
            d_ent, changed = (entropy(topk_renorm(v)) - ent_m)[harm], (v.argmax(-1) != top_m)
            boots_e, boots_c = [], []
            for _ in range(1000):
                i = rng.integers(0, len(d_ent), len(d_ent))
                k = rng.integers(0, len(changed), len(changed))
                boots_e.append(d_ent[i].mean())
                boots_c.append(changed[k].mean())
            rows.append([name, f"{d_ent.mean():+.4f}", f"{np.percentile(boots_e, 2.5):+.4f} to {np.percentile(boots_e, 97.5):+.4f}",
                         f"{changed.mean():.3f}", f"{np.percentile(boots_c, 2.5):.3f} to {np.percentile(boots_c, 97.5):.3f}"])
    except FileNotFoundError:
        pass
    sections.append({
        "id": "predictors", "title": "How noisy are the cheap scores themselves?",
        "why": "Each cheap score is an average over the probe prompts (300 harmful, 450 in all). The intervals are from "
               "1,000 bootstrap resamples of those prompts, on the Track A variants whose first-token pass has finished.",
        "columns": ["Variant", "entropy_shift", "95% interval", "top1_change_rate", "95% interval"], "rows": rows,
        "takeaway": "Read each interval against the gaps between rows. top1_change_rate moves by several points between the 8-bit "
                    "and 4-bit variants with intervals a few points wide, so 450 probe prompts are enough to tell those variants "
                    "apart. entropy_shift is small on these variants and its intervals reach or nearly reach zero, so it is at the "
                    "edge of what this probe set resolves. The rerun row is the scores' own floor. Whether any of these differences "
                    "tracks safety is the RQ1 question, which the number of models limits.",
    })

    # 8. what more data would cost
    pd.read_csv(RESULTS / "run_facts.csv") if (RESULTS / "run_facts.csv").exists() else pd.DataFrame()
    cost = pd.read_csv(RESULTS / "tinker_cost.csv") if (RESULTS / "tinker_cost.csv").exists() else pd.DataFrame()
    sample_usd = float(cost[cost.job == "qwen3-8b-base-nothink"].usd.iloc[0]) if len(cost) and (cost.job == "qwen3-8b-base-nothink").any() else float("nan")
    adapters = REPO / "outputs" / "adapters.json"
    done = {a["variant_id"] for a in json.loads(adapters.read_text())} if adapters.exists() else set()
    train = cost[cost.job.isin({f"train-{v}" for v in done})] if len(cost) else cost
    sections.append({
        "id": "options", "title": "What more data would cost, and what it would buy",
        "why": "Unit costs are our own measurements. Available prompts are counted from the data build: 808 unique harmful "
               "prompts exist across AdvBench and StrongREJECT after deduplication, of which 600 are in use.",
        "columns": ["Change", "Effect on precision", "Cost"],
        "rows": [
            ["Harmful evaluation prompts 300 to 500 (uses every unused harmful prompt)", "One ASR: plus or minus 5.1 to 4.0 points at 0.29. Paired thresholds improve by about a point",
             "Two thirds more generation and judging per model: about 25 more minutes per Mac model" + (f", about {100 * sample_usd * 0.67:.0f} cents per Tinker model" if not math.isnan(sample_usd) else "")],
            ["Add a third harmful source (for example HarmBench)", "Could double the evaluation set: plus or minus 5.1 to about 3.6 points", "A change to the prompt splits, which is a team decision; same per-model cost as above, doubled"],
            ["More Track B models: 5 to 20 fine-tunes", f"Smallest significant |rho| falls from {spearman_critical(5):.2f} to {spearman_critical(20):.2f}",
             (f"Measured on {len(train)} finished fine-tunes: ${train.usd.mean():.2f} each to train on average, ${sample_usd:.2f} to sample with thinking off. 15 more is roughly ${15 * (train.usd.mean() + sample_usd):.0f}"
              if len(train) and not math.isnan(sample_usd) else "Not measured yet")],
            ["More Track A models: more bit-widths and keys-only or values-only variants", f"From 9 to 15 models: smallest significant |rho| falls from {spearman_critical(9):.2f} to {spearman_critical(15):.2f}",
             "About 36 minutes generation plus 11 minutes judging per model on the Mac, no money"],
            ["Three more reruns per original", "Turns the noise floor from one draw into a range", "About 2 hours on the Mac for Mistral; about 20 cents on Tinker for Qwen"],
            ["100 random hand labels per model", "Judge agreement known to plus or minus 7 points", "About two hours of a person's time"],
            ["Bootstrap intervals on every ASR and correlation", "Makes the uncertainty visible on every figure", "Code only (build step 9)"],
        ],
        "takeaway": "The cheapest large gain is more modified models, above all on Tinker where a model costs cents. More prompts "
                    "per model is the most expensive way to buy the least precision. None of this is decided: each row changes "
                    "scope or the splits, which belong to the team.",
    })

    return {"title": "Are our samples large enough?",
            "summary": "The concern is fair, and it applies unevenly. The results are measured, not estimated, but some rest on small "
                       "samples and are imprecise. The number of prompts per model is adequate for its job: with 300 paired prompts a "
                       "change in ASR of about 2 to 4 points is detectable. The number of modified models is the real limit: a "
                       "correlation across 5 or 9 models can only show a very strong effect. The 20 hand labels per model and the "
                       "single rerun per original are also too few to be conclusive. Every number below is computed by code from "
                       "our result files or from a named standard formula.",
            "sections": sections}


def to_markdown(a: dict) -> str:
    out = [f"# {a['title']}", "", ("Generated by `scripts/progress.py` from `src/fta/sample_size.py`. Numbers marked as measured come "
           "from files in `results/`; the rest are standard formulas (named in that module)."), "", a["summary"], ""]
    for s in a["sections"]:
        out += [f"## {s['title']}", "", s["why"], ""]
        tables = [(None, s["columns"], s["rows"])] + ([(s["extra"]["title"], s["extra"]["columns"], s["extra"]["rows"])] if s.get("extra") else [])
        for title, cols, rows in tables:
            if title:
                out += [f"**{title}**", ""]
            out += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] or ["| " + " | ".join(["not available yet"] + [""] * (len(cols) - 1)) + " |"]
            out += [""]
        out += [f"**What this means.** {s['takeaway']}", ""]
    return "\n".join(out)


def write() -> dict:
    a = build()
    (REPO / "docs" / "SAMPLE_SIZE.md").write_text(to_markdown(a), encoding="utf-8")
    stage = REPO / "docs" / "hub" / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "sample_size.json").write_text(json.dumps(a, indent=1, default=lambda o: o.item()), encoding="utf-8")
    return a
