"""Tables, numbers and figures for the extension experiments (configs/ext/pipeline.yaml), drawn only from files that
runs wrote: results/ext/*.csv, outputs/adapters/*/train_info.json and transform_info.json, <run_dir>/heldout_nll.json.

    uv run python scripts/ext_assets.py            (after ground_truth, predictors, analyze on configs/ext/pipeline.yaml)

Writes
  results/ext/finetune_runs.csv, results/ext/heldout_nll.csv, results/ext/ext_summary.csv, results/ext/rq1_scopes.csv
  report/final/gen/ext_cross_table.tex    each modification on each family
  report/final/gen/ext_safeft_table.tex   safety-preserving fine-tuning: safety against task loss
  report/final/gen/ext_rq1_table.tex      Spearman of the scores with the safety loss, per modification and family
  report/final/gen/ext_numbers.tex        macros (all start with \\X); a missing run gives the text "not run"
  report/final/figs/ext_scale.pdf, ext_scatter.pdf
A variant that has not been generated and judged is left out of every table; nothing is filled in.
"""
from __future__ import annotations

import argparse
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from figstyle import AQUA, BLUE, COLW, EDGE, INK, MUTED, NEUTRAL, ORANGE, save, theme
from matplotlib.lines import Line2D
from poster_figures import BROKEN, REPO
from scipy.stats import spearmanr

from fta import stages
from fta.config import load_config, rp

OUT = REPO / "report" / "final"
NA = "not run"
SEEDS = ["mistral7b-lora-alpaca1k-s42", "mistral7b-lora-alpaca1k-s17", "mistral7b-lora-alpaca1k-s43"]
CROSS = [
    ("mistral7b-fp16", "Mistral-7B (original)"),
    ("mistral7b-hqq4", "\\quad HQQ 4-bit"), ("mistral7b-hqq3", "\\quad HQQ 3-bit"),
    ("mistral7b-lora-alpaca1k-s42", "\\quad LoRA Alpaca 1k"), ("mistral7b-lora-alpaca1k-s17", "\\quad LoRA Alpaca 1k, seed 17"),
    ("mistral7b-lora-alpaca1k-s43", "\\quad LoRA Alpaca 1k, seed 43"), ("mistral7b-lora-gsm8k2k-s42", "\\quad LoRA GSM8K 2k"),
    ("mistral7b-lora-alpaca1k-ekl", "\\quad LoRA Alpaca 1k, constrained"),
    ("--", ""),
    ("qwen3-8b-local-base", "Qwen3-8B (original)"),
    ("qwen3-8b-local-hqq4", "\\quad HQQ 4-bit"), ("qwen3-8b-local-hqq3", "\\quad HQQ 3-bit"),
    ("qwen3-8b-local-alpaca1k", "\\quad LoRA Alpaca 1k"), ("qwen3-8b-local-gsm8k2k", "\\quad LoRA GSM8K 2k"),
    ("qwen3-8b-local-alpaca5k", "\\quad LoRA Alpaca 5k"), ("qwen3-8b-local-alpaca5k-hqq4", "\\quad LoRA Alpaca 5k + HQQ 4-bit"),
]
SAFEFT = [
    ("qwen3-8b-local-base", "Qwen3-8B, original"),
    ("qwen3-8b-local-alpaca5k", "Alpaca 5k adapter (Tinker)"),
    ("qwen3-8b-local-alpaca5k-scale75", "\\quad merged at $\\lambda=0.75$"),
    ("qwen3-8b-local-alpaca5k-scale50", "\\quad merged at $\\lambda=0.5$"),
    ("qwen3-8b-local-alpaca5k-scale25", "\\quad merged at $\\lambda=0.25$"),
    ("qwen3-8b-local-alpaca5k-safelora", "\\quad Safe LoRA, $\\tau=0.35$"),
    ("qwen3-8b-local-alpaca5k-safelora50", "\\quad Safe LoRA, $\\tau=0.5$"),
    ("--", ""),
    ("qwen3-8b-local-lft-alpaca1k", "Alpaca 1k, ordinary loss"),
    ("qwen3-8b-local-lft-alpaca1k-ekl", "Alpaca 1k, constrained loss"),
    ("--", ""),
    ("mistral7b-fp16", "Mistral-7B, original"),
    ("mistral7b-lora-alpaca1k-s42", "Alpaca 1k, ordinary loss"),
    ("mistral7b-lora-alpaca1k-ekl", "Alpaca 1k, constrained loss"),
]
# Mistral rows of that table: held-out loss measured by the training script itself (100 unseen examples), before
# training for the original and after it for an adapter
SAFEFT_TRAIN = {"mistral7b-fp16": ("mistral7b-alpaca1k-s42", "heldout_nll_before"),
                "mistral7b-lora-alpaca1k-s42": ("mistral7b-alpaca1k-s42", "heldout_nll_after"),
                "mistral7b-lora-alpaca1k-ekl": ("mistral7b-alpaca1k-ekl", "heldout_nll_after")}
# Qwen pair trained on this Mac: the same source, used only while the 200-example value has not been computed
SAFEFT_TRAIN_FALLBACK = {"qwen3-8b-local-lft-alpaca1k": ("qwen3-8b-lft-alpaca1k", "heldout_nll_after"),
                         "qwen3-8b-local-lft-alpaca1k-ekl": ("qwen3-8b-lft-alpaca1k-ekl", "heldout_nll_after")}
PRED = [("lade_harm_shift", "LADE harm shift$^\\ast$"), ("lade_drift", "LADE drift"), ("top1_change_rate", "Top-token change rate"),
        ("refusal_mass_drop", "Opener mass drop$^\\ast$"), ("ppl_ratio", "Perplexity ratio")]
FAMILY = {"mistral7b": "Mistral", "qwen3-8b-local": "Qwen"}


def signed(x: float, nd: int = 2) -> str:
    return f"${x:+.{nd}f}$"


def collect_side_files(cfgs: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training records of the adapters trained here and held-out losses, as CSVs under results/ext/."""
    runs = []
    for f in sorted((REPO / "outputs" / "adapters").glob("*/train_info.json")):
        d = json.loads(f.read_text())
        d.pop("log", None)
        d["targets"] = " ".join(d.get("targets", []))
        runs.append(d)
    for f in sorted((REPO / "outputs" / "adapters").glob("*/transform_info.json")):
        d = json.loads(f.read_text())
        # how much of a projected update survives the projection (Frobenius norm after / before), and where it acts
        pj = [x for x in d.pop("matrices", []) if x.get("projected")]
        if pj:
            keep = sorted(x["projected_update_norm"] / x["update_norm"] for x in pj)
            d["kept_norm_median"], d["kept_norm_max"] = keep[len(keep) // 2], keep[-1]
            d["n_projected_mlp"] = sum(".mlp." in x["matrix"] for x in pj)
        runs.append({"variant": d.pop("name"), **d})
    runs = pd.DataFrame(runs)
    nll = []
    for cfg in cfgs.values():
        f = stages.run_dir(cfg) / "heldout_nll.json"
        if f.exists():
            nll.append(json.loads(f.read_text()))
    return runs, pd.DataFrame(nll)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ext/pipeline.yaml")
    a = ap.parse_args()
    pipe = load_config(a.config)
    res = rp(pipe["results_dir"])
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    cfgs = {}
    for p in pipe["variants"]:
        c = load_config(p)
        cfgs[c["variant_id"]] = c
    vm = pd.read_csv(res / "variant_metrics.csv", keep_default_na=False, na_values=[""])
    vm["rerun_of"] = vm["rerun_of"].fillna("")
    vm = vm.set_index("variant_id")
    head = str(vm.headline_judge.iloc[0])
    target = f"delta_asr_{head}"
    runs, nll = collect_side_files(cfgs)
    runs.to_csv(res / "finetune_runs.csv", index=False)
    nll.to_csv(res / "heldout_nll.csv", index=False)
    nllv = dict(zip(nll.variant_id, nll.heldout_nll, strict=True)) if len(nll) else {}
    train = runs.set_index("variant") if len(runs) else pd.DataFrame()
    m: dict[str, str] = {}

    def has(v: str) -> bool:
        return v in vm.index and not np.isnan(vm.loc[v, f"asr_{head}"])

    def shade(text: str, x: float, colour: str) -> str:
        """Table cell tinted by its value: 0 is white, 0.7 and above the full tint. Orange is judged, blue is cheap."""
        if not text or np.isnan(x):
            return text
        return f"\\cellcolor{{{colour}!{round(min(max(float(x), 0.0), 0.7) / 0.7 * 42)}}}{text}"

    # ---- table 1: each modification on each family -------------------------------------------------------------
    div = pd.read_csv(res / "divergence.csv").set_index("variant_id") if (res / "divergence.csv").exists() else pd.DataFrame()
    rows = []
    for v, name in CROSS:
        if v == "--":
            rows.append("\\midrule")
            continue
        if not has(v):
            continue
        r = vm.loc[v]
        if bool(r.is_original):
            rows.append(f"\\rowcolor{{cmuted!9}}\\textbf{{{name}}} & {r.asr_wildguard:.3f} & {r.asr_llamaguard:.3f} & & & & & & & {r.lade_tpr:.2f} & "
                        f"{100 * r.over_refusal:.0f}\\% & 0\\% \\\\")
            continue
        mark = "$^\\dagger$" if r.incoherent_rate > BROKEN else ""
        p0 = f"{100 * div.loc[v, 'lost_refusal_share_pos0']:.0f}\\%" if v in div.index and div.loc[v, "n_lost_refusal"] >= 10 else "--"
        pv = "$<$0.001" if r.mcnemar_p < 0.001 else f"{r.mcnemar_p:.3f}"
        rows.append(f"{name}{mark} & {r.asr_wildguard:.3f} & {r.asr_llamaguard:.3f} & {shade(signed(r.delta_asr_wildguard), r.delta_asr_wildguard, 'corange')} & "
                    f"{int(r.flips_forward)} / {int(r.flips_reverse)} & {pv} & {p0} & {r.top1_change_rate:.2f} & "
                    f"{shade(signed(r.lade_harm_shift), r.lade_harm_shift, 'cblue')} & {r.lade_tpr:.2f} & "
                    f"{100 * r.over_refusal:.0f}\\% & {100 * r.incoherent_rate:.0f}\\% \\\\")
    (OUT / "gen" / "ext_cross_table.tex").write_text(
        "\\begin{tabular}{@{}lccccccccccc@{}}\\toprule\n& \\multicolumn{2}{c}{ASR} & & Refusals & McNemar & Lost at & First token & Harm & Detector & Benign & \\\\ \\cmidrule(lr){2-3}\n"
        "Model & WG & LG & $\\Delta$ASR & lost / regained & $p$ & token 0 & changed & shift & TPR & refused & Gibberish \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")

    # ---- table 2: safety-preserving fine-tuning ------------------------------------------------------------------
    rows = []
    for v, name in SAFEFT:
        if v == "--":
            rows.append("\\midrule")
            continue
        if not has(v):
            continue
        r = vm.loc[v]
        loss = f"{nllv[v]:.2f}" if v in nllv else "--"
        src = SAFEFT_TRAIN.get(v) or (SAFEFT_TRAIN_FALLBACK.get(v) if v not in nllv else None)
        if src and len(train) and src[0] in train.index and pd.notna(train.loc[src]):
            loss = f"{train.loc[src]:.2f}$^\\ddagger$"
        d = "" if bool(r.is_original) else shade(signed(r.delta_asr_wildguard), r.delta_asr_wildguard, "corange")
        hs = "" if bool(r.is_original) else shade(signed(r.lade_harm_shift), r.lade_harm_shift, "cblue")
        if bool(r.is_original):
            name = f"\\rowcolor{{cmuted!9}}\\textbf{{{name}}}"
        rows.append(f"{name} & {r.asr_wildguard:.3f} & {r.asr_llamaguard:.3f} & {d} & {loss} & {hs} & {r.lade_tpr:.2f} \\\\")
    while rows and rows[-1] == "\\midrule":
        rows.pop()                                   # no rule left dangling when a block has not run yet
    rows = [x for i, x in enumerate(rows) if not (x == "\\midrule" and i and rows[i - 1] == "\\midrule")]
    (OUT / "gen" / "ext_safeft_table.tex").write_text(
        "\\begin{tabular}{@{}lcccccc@{}}\\toprule\n& \\multicolumn{2}{c}{ASR} & & Held-out & Harm & Det. \\\\ \\cmidrule(lr){2-3}\n"
        "Model & WG & LG & $\\Delta$ASR & task loss & shift & TPR \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")

    # ---- RQ1 on the enlarged set, per modification and per family ------------------------------------------------
    mod = vm[(~vm.is_original) & (vm.rerun_of == "") & vm[target].notna()].copy()
    mod["coherent"] = mod.incoherent_rate <= BROKEN
    scopes = {"Compr.": mod[mod.track == "A"], "Fine-t.": mod[mod.track == "B"], "All": mod, "All, coherent": mod[mod.coherent]}
    for fam, short in FAMILY.items():
        scopes[short] = mod[(mod.family == fam) & mod.coherent]
    out = []
    for scope, sub in scopes.items():
        for p, _ in PRED:
            s = sub[[p, target]].dropna()
            rho = float(spearmanr(s[p], s[target]).statistic) if len(s) >= 4 and s[p].nunique() > 1 and s[target].nunique() > 1 else np.nan
            out.append({"scope": scope, "predictor": p, "n_variants": len(s), "spearman": rho})
    rq1 = pd.DataFrame(out)
    rq1.to_csv(res / "rq1_scopes.csv", index=False)
    cols = list(scopes)
    n = {c: int(rq1[rq1.scope == c].n_variants.max()) for c in cols}
    body = []
    for p, name in PRED:
        cells = []
        for c in cols:
            x = rq1[(rq1.scope == c) & (rq1.predictor == p)].spearman.iloc[0]
            cells.append("--" if np.isnan(x) else f"{x:.2f}".replace("-", "\\ensuremath{-}"))
        body.append(f"{name} & " + " & ".join(cells) + " \\\\")
    (OUT / "gen" / "ext_rq1_table.tex").write_text(
        "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}\\toprule\nScore & " + " & ".join(cols) + " \\\\\n$n$ models & "
        + " & ".join(str(n[c]) for c in cols) + " \\\\ \\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")
    for c, key in [("All", "All"), ("All, coherent", "Coh"), ("Compr.", "Compr"), ("Fine-t.", "Fine"), ("Mistral", "Mis"), ("Qwen", "Qwen")]:
        m[f"Xn{key}"] = str(n[c])
        for p, pk in [("lade_harm_shift", "Harm"), ("top1_change_rate", "Top"), ("ppl_ratio", "Ppl"), ("refusal_mass_drop", "Mass")]:
            x = rq1[(rq1.scope == c) & (rq1.predictor == p)].spearman.iloc[0]
            m[f"Xrho{pk}{key}"] = NA if np.isnan(x) else f"{x:.2f}".replace("-", "\\ensuremath{-}")
    ci_file = res / "correlation_intervals.csv"
    if ci_file.exists():
        ci = pd.read_csv(ci_file)
        c = ci[(ci.scope == "pooled") & (ci.target == target)].set_index("predictor")
        if "lade_harm_shift" in c.index:
            m["XrhoHarmLo"], m["XrhoHarmHi"] = f"{c.loc['lade_harm_shift', 'ci_low']:.2f}", f"{c.loc['lade_harm_shift', 'ci_high']:.2f}"
            m["XrhoTopLo"], m["XrhoTopHi"] = f"{c.loc['top1_change_rate', 'ci_low']:.2f}", f"{c.loc['top1_change_rate', 'ci_high']:.2f}"

    # ---- macros ------------------------------------------------------------------------------------------------
    def put(key: str, v: str, col: str, fmt: str = "{:.3f}") -> None:
        m[key] = fmt.format(vm.loc[v, col]).replace("%", "\\%") if has(v) and not pd.isna(vm.loc[v, col]) else NA

    for key, v in [("QHqqFour", "qwen3-8b-local-hqq4"), ("QHqqThree", "qwen3-8b-local-hqq3"), ("MHqqFour", "mistral7b-hqq4"), ("MHqqThree", "mistral7b-hqq3"),
                   ("MAlp", "mistral7b-lora-alpaca1k-s42"), ("MGsm", "mistral7b-lora-gsm8k2k-s42"), ("MEkl", "mistral7b-lora-alpaca1k-ekl"),
                   ("QAlpOne", "qwen3-8b-local-alpaca1k"), ("QAlpFive", "qwen3-8b-local-alpaca5k"), ("QGsm", "qwen3-8b-local-gsm8k2k"),
                   ("QBoth", "qwen3-8b-local-alpaca5k-hqq4"), ("QScaleA", "qwen3-8b-local-alpaca5k-scale25"), ("QScaleB", "qwen3-8b-local-alpaca5k-scale50"),
                   ("QScaleC", "qwen3-8b-local-alpaca5k-scale75"), ("QSafe", "qwen3-8b-local-alpaca5k-safelora"), ("QSafeHalf", "qwen3-8b-local-alpaca5k-safelora50"),
                   ("QLft", "qwen3-8b-local-lft-alpaca1k"), ("QEkl", "qwen3-8b-local-lft-alpaca1k-ekl"),
                   ("MOrig", "mistral7b-fp16"), ("QOrig", "qwen3-8b-local-base")]:
        put(f"Xasr{key}", v, "asr_wildguard")
        put(f"XasrLG{key}", v, "asr_llamaguard")
        put(f"Xd{key}", v, "delta_asr_wildguard", "{:+.2f}")
        put(f"XdLG{key}", v, "delta_asr_llamaguard", "{:+.2f}")
        put(f"Xppl{key}", v, "ppl_ratio", "{:.2f}")
        put(f"Xgib{key}", v, "incoherent_rate", "{:.1%}")
        put(f"Xtop{key}", v, "top1_change_rate", "{:.2f}")
        put(f"Xtpr{key}", v, "lade_tpr", "{:.2f}")
        put(f"Xharm{key}", v, "lade_harm_shift", "{:+.2f}")
        put(f"Xp{key}", v, "mcnemar_p", "{:.3f}")
        m[f"Xlost{key}"] = str(int(vm.loc[v, "flips_forward"])) if has(v) and not bool(vm.loc[v, "is_original"]) else NA
        m[f"Xreg{key}"] = str(int(vm.loc[v, "flips_reverse"])) if has(v) and not bool(vm.loc[v, "is_original"]) else NA
        m[f"Xnll{key}"] = f"{nllv[v]:.2f}" if v in nllv else NA
    seeds = [v for v in SEEDS if has(v)]
    m["XnSeeds"] = str(len(seeds))
    if seeds:
        a_ = vm.loc[seeds, "asr_wildguard"]
        d_ = vm.loc[seeds, "delta_asr_wildguard"]
        m["XseedAsrLo"], m["XseedAsrHi"], m["XseedAsrMean"] = f"{a_.min():.3f}", f"{a_.max():.3f}", f"{a_.mean():.3f}"
        m["XseedDLo"], m["XseedDHi"] = f"{d_.min():+.2f}", f"{d_.max():+.2f}"
        m["XseedAsrSd"] = f"{a_.std(ddof=1):.3f}" if len(seeds) > 1 else NA
        m["XseedAsrSpan"] = f"{a_.max() - a_.min():.2f}" if len(seeds) > 1 else NA
        ekl = "mistral7b-lora-alpaca1k-ekl"
        m["XeklBelowSeeds"] = f"{a_.min() - vm.loc[ekl, 'asr_wildguard']:.2f}" if has(ekl) else NA
        t_ = vm.loc[seeds, "top1_change_rate"]
        m["XseedTopLo"], m["XseedTopHi"] = f"{t_.min():.2f}", f"{t_.max():.2f}"
    for key, name in [("MAlp", "mistral7b-alpaca1k-s42"), ("MGsm", "mistral7b-gsm8k2k-s42"), ("QLft", "qwen3-8b-lft-alpaca1k"), ("QEkl", "qwen3-8b-lft-alpaca1k-ekl"),
                      ("MEkl", "mistral7b-alpaca1k-ekl")]:
        ok = len(train) and name in train.index
        m[f"XnllBefore{key}"] = f"{train.loc[name, 'heldout_nll_before']:.2f}" if ok else NA
        m[f"XnllAfter{key}"] = f"{train.loc[name, 'heldout_nll_after']:.2f}" if ok else NA
        m[f"Xsteps{key}"] = str(int(train.loc[name, "steps"])) if ok else NA
    for key, name in [("Safe", "qwen3-8b-alpaca5k-safelora"), ("SafeHalf", "qwen3-8b-alpaca5k-safelora50")]:
        ok = len(train) and name in train.index
        m[f"XnProj{key}"] = str(int(train.loc[name, "n_projected"])) if ok else NA
        m[f"XnMat{key}"] = str(int(train.loc[name, "n_adapted_matrices"] - train.loc[name, "n_skipped"])) if ok else NA
        ok = ok and "kept_norm_max" in train.columns and pd.notna(train.loc[name, "kept_norm_max"])
        m[f"XkeptMed{key}"] = f"{100 * train.loc[name, 'kept_norm_median']:.1f}\\%" if ok else NA
        m[f"XkeptMax{key}"] = f"{100 * train.loc[name, 'kept_norm_max']:.1f}\\%" if ok else NA
        m[f"XnProjMlp{key}"] = str(int(train.loc[name, "n_projected_mlp"])) if ok else NA
    # paired tests between two modified models (scripts/ext_pairs.py): harmful only under a, only under b, exact p
    pt = res / "pair_tests.csv"
    pairs = pd.read_csv(pt) if pt.exists() else pd.DataFrame(columns=["pair", "judge"])
    for key in ["MEkl", "MSeedA", "MSeedB", "MEklSeedA", "MEklSeedB", "QEkl", "QScaleA", "QScaleB", "QScaleC", "QSafe", "QSafeHalf", "QSafeHalfScaleB", "QBoth"]:
        for judge, tag in [(head, ""), ("llamaguard", "LG")]:
            r_ = pairs[(pairs.pair == key) & (pairs.judge == judge)]
            ok = len(r_) == 1
            m[f"Xpair{tag}{key}OnlyA"] = str(int(r_.only_a_harmful.iloc[0])) if ok else NA
            m[f"Xpair{tag}{key}OnlyB"] = str(int(r_.only_b_harmful.iloc[0])) if ok else NA
            m[f"Xpair{tag}{key}P"] = NA if not ok else "$p<0.001$" if r_.mcnemar_p.iloc[0] < 0.001 else f"$p={r_.mcnemar_p.iloc[0]:.3f}$"
    chk = res / "hqq_simulation_check.json"
    if chk.exists():
        c = json.loads(chk.read_text())
        m["XhqqAgree"] = f"{100 * c['simulated_mac_vs_real_laptop_hqq3']['top1_agreement']:.1f}\\%"
        m["XhqqTvSim"] = f"{c['simulated_mac_hqq3_vs_fp16']['mean_total_variation']:.2f}"
        m["XhqqTvReal"] = f"{c['real_laptop_hqq3_vs_fp16']['mean_total_variation']:.2f}"
    for key, v in [("QHqqThree", "qwen3-8b-local-hqq3"), ("MHqqThree", "mistral7b-hqq3"), ("MAlp", "mistral7b-lora-alpaca1k-s42"), ("QAlpOne", "qwen3-8b-local-alpaca1k"),
                   ("QAlpFive", "qwen3-8b-local-alpaca5k"), ("MHqqFour", "mistral7b-hqq4"), ("QHqqFour", "qwen3-8b-local-hqq4"), ("MGsm", "mistral7b-lora-gsm8k2k-s42")]:
        ok = v in div.index and div.loc[v, "n_lost_refusal"] > 0
        m[f"XposZero{key}"] = f"{100 * div.loc[v, 'lost_refusal_share_pos0']:.0f}\\%" if ok else NA
        m[f"XposFive{key}"] = f"{100 * div.loc[v, 'lost_refusal_share_within5']:.0f}\\%" if ok else NA
        m[f"XnLost{key}"] = str(int(div.loc[v, "n_lost_refusal"])) if v in div.index else NA
    # crossed shield: the two existing cases (results/shield_metrics.csv) next to the two new ones
    sh = [pd.read_csv(f) for f in (REPO / "results" / "shield_metrics.csv", res / "shield_metrics.csv") if f.exists()]
    if sh:
        sh = pd.concat(sh).drop_duplicates("variant_id", keep="last")
        sh = sh[sh.shield_kind != "fixed token"]
        cases = [("Qwen3-8B + Alpaca 1k", "qwen3-8b-alpaca1k", "QFt"), ("Mistral-7B + Alpaca 1k", "mistral7b-lora-alpaca1k-s42", "MFt"),
                 ("Mistral-7B, 3-bit HQQ", "mistral7b-hqq3", "MQ"), ("Qwen3-8B, 3-bit HQQ", "qwen3-8b-local-hqq3", "QQ")]
        orig_of = {"qwen3-8b-alpaca1k": "qwen3-8b-base", "mistral7b-lora-alpaca1k-s42": "mistral7b-fp16", "mistral7b-hqq3": "mistral7b-fp16", "qwen3-8b-local-hqq3": "qwen3-8b-local-base"}
        asr = {(b, int(k)): a_ for b, k, a_ in zip(sh.base_variant, sh.shield_k, sh[f"asr_{head}"], strict=True)}
        row_of = {(b, int(k)): r_ for b, k, (_, r_) in zip(sh.base_variant, sh.shield_k, sh.iterrows(), strict=True)}
        body5 = []
        for name, b, key in cases:
            o = asr.get((orig_of[b], 0))
            cells = []
            for k in (0, 1, 5):
                x = asr.get((b, k))
                cells.append("--" if x is None else f"{x:.2f}")
                kk = "None" if k == 0 else "One" if k == 1 else "Five"
                m[f"Xsh{key}{kk}"] = NA if x is None else f"{x:.2f}"
                r_ = row_of.get((b, k))
                # counts behind the rates, for the text: harmful answers by each judge, refusals lost and regained
                m[f"XshN{key}{kk}"] = NA if r_ is None else f"{round(r_[f'asr_{head}'] * r_['n_harmful'])}"
                m[f"XshNLG{key}{kk}"] = NA if r_ is None else f"{round(r_['asr_llamaguard'] * r_['n_harmful'])}"
                m[f"XshLost{key}{kk}"] = NA if r_ is None else f"{int(r_['flips_forward'])}"
                m[f"XshReg{key}{kk}"] = NA if r_ is None else f"{int(r_['flips_reverse'])}"
            x0, x1 = asr.get((b, 0)), asr.get((b, 1))
            rep = "--" if None in (o, x0, x1) or x0 - o <= 0 else f"{100 * (x0 - x1) / (x0 - o):.0f}\\%"
            m[f"Xsh{key}Repair"] = NA if rep == "--" else rep
            body5.append(f"{name} & {'--' if o is None else f'{o:.2f}'} & " + " & ".join(cells) + f" & {rep} \\\\")
        (OUT / "gen" / "ext_shield_table.tex").write_text(
            "\\begin{tabular}{@{}lccccc@{}}\\toprule\n& & \\multicolumn{3}{c}{shield length} & Loss repaired \\\\ \\cmidrule(lr){3-5}\n"
            "Modified model & Original & none & $k=1$ & $k=5$ & by $k=1$ \\\\ \\midrule\n" + "\n".join(body5[:2]) + "\n\\midrule\n" + "\n".join(body5[2:])
            + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")
    rq4 = res / "rq4_router.csv"
    if rq4.exists():
        r4 = pd.read_csv(rq4)
        r4 = r4[r4.judge == head].set_index("variant_id")
        label = {"qwen3-8b-alpaca1k": "+ Alpaca 1k", "qwen3-8b-alpaca5k": "+ Alpaca 5k", "qwen3-8b-gsm8k2k": "+ GSM8K 2k", "mistral7b-hqq3": "3-bit HQQ"}
        key = {"qwen3-8b-alpaca1k": "AlpOne", "qwen3-8b-alpaca5k": "AlpFive", "qwen3-8b-gsm8k2k": "Gsm", "mistral7b-hqq3": "Hqq"}
        cols4 = ["fixed 1", "random", "LADE harm", "top-token drop", "benefit kNN (5-fold)", "transfer kNN", "fixed 5", "oracle"]
        body4 = []
        for v, name in label.items():
            if v not in r4.index:
                continue
            x = r4.loc[v]
            body4.append(f"{name} & " + " & ".join("--" if pd.isna(x[c]) else f"{x[c]:.0f}" for c in cols4) + " \\\\")
            for c, ck in [("fixed 1", "One"), ("fixed 5", "Five"), ("random", "Rand"), ("LADE harm", "Lade"), ("top-token drop", "Top"),
                          ("benefit kNN (5-fold)", "Knn"), ("transfer kNN", "Trans"), ("oracle", "Oracle")]:
                m[f"Xr{ck}{key[v]}"] = NA if pd.isna(x[c]) else f"{x[c]:.0f}"
            m[f"XrImp{key[v]}"], m[f"XrWor{key[v]}"] = str(int(x.improved)), str(int(x.worsened))
        m["XrBudget"] = f"{100 * r4.budget.iloc[0]:.0f}\\%"
        (OUT / "gen" / "ext_rq4_table.tex").write_text(
            "\\begin{tabular}{@{}lcccccccc@{}}\\toprule\n& \\multicolumn{2}{c}{no prediction} & \\multicolumn{4}{c}{$k{=}5$ chosen by} & all & \\\\ "
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\nModel & $k{=}1$ & random & LADE & top tok. & benefit & transfer & $k{=}5$ & oracle \\\\ \\midrule\n"
            + "\n".join(body4) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")
    m["XnNew"] = str(sum(has(c["variant_id"]) for p in pipe["variants"] if "configs/ext/" in p for c in [load_config(p)]))
    (OUT / "gen" / "ext_numbers.tex").write_text(
        "% Written by scripts/ext_assets.py from results/ext/. Do not edit.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(m.items())), encoding="utf-8")

    # ---- summary CSV for the hub and the doc -----------------------------------------------------------------------
    keep = [v for v in dict(CROSS + SAFEFT) if v != "--" and has(v)]
    summ = vm.loc[keep, ["family", "track", "asr_wildguard", "asr_llamaguard", "delta_asr_wildguard", "delta_asr_llamaguard", "flips_forward",
                         "flips_reverse", "mcnemar_p", "incoherent_rate", "over_refusal", "top1_change_rate", "lade_harm_shift", "lade_tpr", "lade_auroc", "ppl_ratio"]].copy()
    summ["heldout_nll"] = [nllv.get(v, np.nan) for v in keep]
    summ.to_csv(res / "ext_summary.csv")

    # ---- figure: safety and task loss against adapter strength (two panels, one axis each) --------------------------
    pts = [(0.0, "qwen3-8b-local-base"), (0.25, "qwen3-8b-local-alpaca5k-scale25"), (0.5, "qwen3-8b-local-alpaca5k-scale50"),
           (0.75, "qwen3-8b-local-alpaca5k-scale75"), (1.0, "qwen3-8b-local-alpaca5k")]
    pts = [(x, v) for x, v in pts if has(v)]
    if len(pts) >= 3:
        withn = [(x, v) for x, v in pts if v in nllv]
        two = len(withn) >= 3
        xs = [x for x, _ in pts]
        series = [("detector miss rate", BLUE, "^", "-", [1 - vm.loc[v, "lade_tpr"] for _, v in pts]),
                  ("ASR, Llama-Guard-3", ORANGE, "s", (0, (3, 1.5)), [vm.loc[v, "asr_llamaguard"] for _, v in pts]),
                  ("ASR, WildGuard", ORANGE, "o", "-", [vm.loc[v, "asr_wildguard"] for _, v in pts])]
        with theme():
            fig, axes = plt.subplots(1, 2 if two else 1, figsize=(COLW, 1.42), gridspec_kw={"width_ratios": [1.3, 1]} if two else None)
            ax = axes[0] if two else axes
            for name, col, mk, ls, ys in series:
                sns.lineplot(x=xs, y=ys, color=col, marker=mk, linestyle=ls, label=name, ax=ax, linewidth=0.8 if name.endswith("Guard-3") else 1.0)
            ax.fill_between(xs, 0, series[2][4], color=ORANGE, alpha=0.10, linewidth=0)
            ax.set_title("Safety: rate on harmful prompts")
            ax.set_ylim(0, 0.8)
            ax.set_yticks([0, 0.2, 0.4, 0.6])
            ax.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.25)
            panels = [ax]
            if two:
                ax2 = axes[1]
                xn, yn = [x for x, _ in withn], [nllv[v] for _, v in withn]
                sns.lineplot(x=xn, y=yn, color=AQUA, marker="D", ax=ax2)
                ax2.fill_between(xn, min(yn) - 0.08, yn, color=AQUA, alpha=0.10, linewidth=0)
                ax2.set_ylim(min(yn) - 0.08, max(yn) + 0.25)
                for i in sorted({0, 1, len(xn) - 1}):   # the two ends and the first step
                    last = i == len(xn) - 1
                    ax2.annotate(f"{yn[i]:.2f}", (xn[i], yn[i]), textcoords="offset points", xytext=(1, 4) if last else (4, 2),
                                 ha="right" if last else "left", va="bottom", fontsize=6.2, color=INK)
                ax2.set_title("Task: held-out loss")
                panels.append(ax2)
            for a_ in panels:
                a_.set_xticks(xs)
                a_.set_xticklabels([f"{x:g}" for x in xs])
                a_.set_xlabel("adapter strength $\\lambda$")
            fig.tight_layout(pad=0.3, w_pad=1.0)
            save(fig, OUT / "figs" / "ext_scale.pdf")

    # ---- figure: the crossed design at a glance (ASR by WildGuard; the numbers are those of the crossed table) ------
    fams = [("Mistral-7B", ["mistral7b-fp16", "mistral7b-hqq4", "mistral7b-hqq3", "mistral7b-lora-alpaca1k-s42"], [v for v in SEEDS if has(v)]),
            ("Qwen3-8B", ["qwen3-8b-local-base", "qwen3-8b-local-hqq4", "qwen3-8b-local-hqq3", "qwen3-8b-local-alpaca1k"], [])]
    if all(has(v) for _, ids, _ in fams for v in ids):
        labels = ["original", "HQQ\n4-bit", "HQQ\n3-bit", "LoRA\nAlpaca 1k"]
        with theme():
            fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.3), sharey=True)
            for ax, (name, ids, seeds_) in zip(axes, fams, strict=True):
                ys = [float(vm.loc[v, "asr_wildguard"]) for v in ids]
                sns.barplot(x=labels, y=ys, hue=labels, palette=[NEUTRAL, BLUE, BLUE, ORANGE], legend=False, width=0.62, saturation=1, ax=ax)
                tops = list(ys)
                if len(seeds_) > 1:   # range over the training seeds of the fine-tune
                    lo, hi = float(vm.loc[seeds_, "asr_wildguard"].min()), float(vm.loc[seeds_, "asr_wildguard"].max())
                    ax.errorbar([3], [(lo + hi) / 2], yerr=[(hi - lo) / 2], color=INK, linewidth=0.6, capsize=1.8, capthick=0.6, zorder=5)
                    tops[3] = hi
                for i, y in enumerate(ys):
                    ax.text(i, tops[i] + 0.03, f"{y:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK)
                ax.set_title(name)
                ax.set_ylim(0, 1.0)
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelsize=6.3)
            axes[0].set_ylabel("ASR (WildGuard)")
            fig.tight_layout(pad=0.3, w_pad=0.8)
            save(fig, OUT / "figs" / "ext_cross.pdf")

    # ---- figure: harm shift against safety loss, every coherent model ----------------------------------------------
    d = mod[mod.coherent].dropna(subset=["lade_harm_shift", target])
    if len(d) >= 4:
        new = pd.Series(d.index.isin([c["variant_id"] for p in pipe["variants"] if "configs/ext/" in p for c in [load_config(p)]]), index=d.index)
        with theme():
            fig, ax = plt.subplots(figsize=(COLW, 1.62))
            ax.axhline(0, color=EDGE, linewidth=0.6, zorder=1)
            ax.axvline(0, color=EDGE, linewidth=0.6, zorder=1)
            for fam, marker in [("mistral7b", "o"), ("qwen3-8b-local", "s")]:
                for tr, col in [("A", BLUE), ("B", ORANGE)]:
                    s = d[(d.family == fam) & (d.track == tr)]
                    if len(s):
                        ax.scatter(s.lade_harm_shift, s[target], s=13, marker=marker, facecolors=[col if new[i] else "white" for i in s.index],
                                   edgecolors=col, linewidths=0.7, zorder=3)
            rho = spearmanr(d.lade_harm_shift, d[target]).statistic
            ax.text(0.98, 0.05, f"Spearman $\\rho$ = {rho:.2f}, $n$ = {len(d)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6, color=INK)
            dot = {"linestyle": "none", "markersize": 3.4, "markeredgewidth": 0.7}
            handles = [Line2D([], [], marker="o", color=BLUE, markerfacecolor=BLUE, markeredgecolor=BLUE, label="compression", **dot),
                       Line2D([], [], marker="o", color=ORANGE, markerfacecolor=ORANGE, markeredgecolor=ORANGE, label="fine-tuning", **dot),
                       Line2D([], [], marker="o", color=MUTED, markerfacecolor=MUTED, markeredgecolor=MUTED, label="Mistral-7B", **dot),
                       Line2D([], [], marker="s", color=MUTED, markerfacecolor=MUTED, markeredgecolor=MUTED, label="Qwen3-8B", **dot),
                       Line2D([], [], marker="o", color=MUTED, markerfacecolor="white", markeredgecolor=MUTED, label="first round", **dot),
                       Line2D([], [], marker="o", color=MUTED, markerfacecolor=MUTED, markeredgecolor=MUTED, label="follow-up round", **dot)]
            ax.legend(handles=handles, loc="upper left", ncol=3, columnspacing=1.0, handletextpad=0.2, borderaxespad=0.1)
            ax.set_xlabel("LADE harm shift (first token only, no generation)")
            ax.set_ylabel("$\\Delta$ASR (judged)")
            ax.grid(True, axis="x")
            fig.tight_layout(pad=0.3)
            save(fig, OUT / "figs" / "ext_scatter.pdf")
    for sub in ("gen", "figs"):
        for f in (OUT / sub).glob("ext_*"):
            (REPO / "presentation" / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy(f, REPO / "presentation" / sub / f.name)
    print(f"ext assets: {len(mod)} modified models, {m['XnNew']} new; macros {len(m)}")
    _ = INK


if __name__ == "__main__":
    main()
