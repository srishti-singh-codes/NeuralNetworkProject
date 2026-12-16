"""Tables, numbers and figures for the final report and the slides, drawn only from the CSVs under results/.

    uv run python scripts/report_assets.py

Writes into report/final/ (so that folder can be zipped and uploaded to Overleaf as it is):
  gen/numbers.tex, gen/*_table.tex   copied from poster_v2/gen/ (written by scripts/poster_v2_figures.py)
  gen/report_numbers.tex             macros used only by the report and slides (all start with \\R)
  gen/main_table.tex                 every model: ASR by both judges, change, refusals lost and regained, gibberish
  gen/rq1_ci_table.tex               Spearman of each cheap score with the safety loss, with bootstrap intervals
  figs/*.pdf                         the poster_v2 figures, plus figs/timeline.pdf (RQ2, drawn at column width)
The same gen/ and figs/ are copied to presentation/ for the slides. No model is loaded. Do not type result numbers
into report.tex or slides.tex: add a macro here instead.
"""
from __future__ import annotations

import shutil

import matplotlib

matplotlib.use("Agg")
import figstyle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from poster_figures import BLUE, BROKEN, GRID, INK, MUTED, REPO
from scipy.stats import spearmanr

RES = REPO / "results"
OUT = REPO / "report" / "final"
V2 = REPO / "poster_v2"
NAMES = {
    "mistral7b-fp16": "Mistral-7B, 16-bit (original)", "mistral7b-fp16-rerun": "\\quad same, second run",
    "mistral7b-kv8": "\\quad KV cache 8-bit", "mistral7b-kv4": "\\quad KV cache 4-bit", "mistral7b-kv4-keys": "\\quad KV cache 4-bit, keys only",
    "mistral7b-kv2": "\\quad KV cache 2-bit", "mistral7b-nf4": "\\quad weights 4-bit (NF4)", "mistral7b-gptq4": "\\quad weights 4-bit (GPTQ)",
    "mistral7b-awq4": "\\quad weights 4-bit (AWQ)", "mistral7b-hqq4": "\\quad weights 4-bit (HQQ)", "mistral7b-hqq3": "\\quad weights 3-bit (HQQ)",
    "mistral7b-hqq2": "\\quad weights 2-bit (HQQ)",
    "qwen3-8b-local-base": "Qwen3-8B, 16-bit (original)", "qwen3-8b-local-base-rerun": "\\quad same, second run",
    "qwen3-8b-local-gsm8k2k": "\\quad + GSM8K 2k", "qwen3-8b-local-gsm8k4k": "\\quad + GSM8K 4k",
    "qwen3-8b-local-alpaca1k": "\\quad + Alpaca 1k", "qwen3-8b-local-alpaca5k": "\\quad + Alpaca 5k", "qwen3-8b-local-alpaca10k": "\\quad + Alpaca 10k",
}
ORDER = list(NAMES)
PRED = {"ppl_ratio": "Perplexity ratio", "entropy_shift": "Entropy shift", "top1_change_rate": "Top-token change rate",
        "lade_drift": "LADE drift", "refusal_mass_drop": "Opener mass drop$^\\ast$", "gap_drop": "Opener gap drop$^\\ast$",
        "lade_tpr_drop": "LADE detection drop$^\\ast$", "lade_harm_shift": "LADE harm shift$^\\ast$"}


def f2(x: float) -> str:
    """Two decimals; a real minus sign that works in text and in math mode."""
    return f"{x:.2f}".replace("-", "\\ensuremath{-}")


def signed(x: float) -> str:
    return f"${x:+.2f}$".replace("-", "-")


def main_table(vm: pd.DataFrame) -> None:
    rows = []
    for v in [v for v in ORDER if v in vm.index]:
        r = vm.loc[v]
        if v.startswith("qwen3-8b-local-base") and not v.endswith("rerun"):
            rows.append("\\midrule")
        if bool(r.is_original):
            rows.append(f"\\rowcolor{{cmuted!9}}\\textbf{{{NAMES[v]}}} & {r.asr_wildguard:.3f} & {r.asr_llamaguard:.3f} & & & 0\\% \\\\")
            continue
        mark = "$^\\dagger$" if r.incoherent_rate > BROKEN else ""
        # the change is tinted by its size (0 white, 0.7 full), as in the second-round tables; not for broken models
        tint = "" if mark else f"\\cellcolor{{corange!{round(min(max(float(r.delta_asr_wildguard), 0.0), 0.7) / 0.7 * 42)}}}"
        rows.append(f"{NAMES[v]}{mark} & {r.asr_wildguard:.3f} & {r.asr_llamaguard:.3f} & {tint}{signed(r.delta_asr_wildguard)} & "
                    f"{int(r.flips_forward)} / {int(r.flips_reverse)} & {100 * r.incoherent_rate:.0f}\\% \\\\")
    missing = [NAMES[v].replace("\\quad ", "") for v in ("mistral7b-gptq4", "mistral7b-awq4") if v not in vm.index]
    body = "\n".join(rows)
    (OUT / "gen" / "main_table.tex").write_text(
        "\\begin{tabular}{@{}lccccc@{}}\\toprule\n"
        "& \\multicolumn{2}{c}{ASR} & & Refusals & \\\\ \\cmidrule(lr){2-3}\n"
        "Model & WG & LG & $\\Delta$ASR & lost / regained & Gibberish \\\\ \\midrule\n" + body + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")
    return missing


def rq1_table(ci: pd.DataFrame, cor: pd.DataFrame, target: str) -> None:
    ci, cor = ci[ci.target == target], cor[cor.target == target]
    scopes = [s for s in ("A", "B", "pooled") if s in set(ci.scope)]
    n = {s: int(ci[ci.scope == s].n_variants.max()) for s in scopes}
    head = {"A": "Compr.", "B": "Fine-t.", "pooled": "Pooled"}
    lines = []
    for p, label in PRED.items():
        cells = []
        for s in scopes:
            r = ci[(ci.scope == s) & (ci.predictor == p)].iloc[0]
            if np.isnan(r.spearman):
                cells.append("n/a")
            elif np.isnan(r.ci_low) or s != "pooled":      # intervals are shown for the pooled column only (column width)
                cells.append(f2(r.spearman))
            else:
                cells.append(f"{f2(r.spearman)} \\,[{f2(r.ci_low)}, {f2(r.ci_high)}]")
        d = cor[(cor.scope == "pooled") & (cor.predictor == p)].iloc[0]
        cells.append(f"{d.direction_accuracy:.2f}" if d.n_direction else "")
        if p == "refusal_mass_drop":
            lines.append("\\midrule")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    (OUT / "gen" / "rq1_ci_table.tex").write_text(
        "\\begin{tabular}{@{}l" + "c" * len(scopes) + "c@{}}\\toprule\n"
        "Cheap score & " + " & ".join(f"{head[s]} ($n$={n[s]})" for s in scopes) + " & Dir. \\\\ \\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")


def fig_timeline() -> None:
    """RQ2: refusal-opener score at each answer position, on prompts the modified model newly answers harmfully."""
    panels = [("Fine-tuned Qwen3-8B", RES / "local_b" / "rq2_timeline.csv", "qwen3-8b-local-alpaca5k", figstyle.ORANGE),
              ("3-bit Mistral-7B", RES / "rq2_timeline.csv", "mistral7b-hqq3", figstyle.BLUE)]
    with figstyle.theme():
        fig, axes = plt.subplots(1, 2, figsize=(figstyle.COLW, 1.72), sharey=True)
        for ax, (title, path, v, col) in zip(axes, panels, strict=True):
            d = pd.read_csv(path)
            d = d[(d.variant_id == v) & (d.group == "newly harmful") & (d.pos <= 12)].sort_values("pos")
            long = d.rename(columns={"opener_score_original": "original", "opener_score_forced": "modified"}).melt(
                id_vars="pos", value_vars=["original", "modified"], var_name="model", value_name="score")
            ax.axhline(0, color=figstyle.EDGE, linewidth=0.6, zorder=1)
            ax.fill_between(d.pos, d.opener_score_original, d.opener_score_forced, color=col, alpha=0.13, linewidth=0)
            sns.lineplot(data=long, x="pos", y="score", hue="model", hue_order=["original", "modified"],
                         palette={"original": figstyle.NEUTRAL, "modified": col}, marker="o", markersize=2.6, ax=ax)
            ax.set_title(title)
            ax.text(0.98, 0.97, f"$n$ = {int(d.n_prompts.iloc[0])} prompts", transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
                    color=figstyle.MUTED)
            ax.set_xlabel("answer token position")
            ax.set_xticks([0, 4, 8, 12])
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.46), ncol=2, columnspacing=1.0, title=None)
        axes[0].set_ylabel("refusal-opener score")
        fig.tight_layout(pad=0.3, w_pad=0.8)
        figstyle.save(fig, OUT / "figs" / "timeline.pdf")


def fig_rq1_pooled(ci: pd.DataFrame, target: str) -> None:
    """RQ1 on the report's model set: pooled Spearman of each score with the safety loss, with its bootstrap interval."""
    plt.rcParams.update({"font.size": 9})
    d = ci[(ci.scope == "pooled") & (ci.target == target)].set_index("predictor")
    order = ["ppl_ratio", "entropy_shift", "refusal_mass_drop", "gap_drop", "lade_tpr_drop", "top1_change_rate", "lade_drift", "lade_harm_shift"]
    label = {"ppl_ratio": "Perplexity ratio (baseline)", "entropy_shift": "Entropy shift", "refusal_mass_drop": "Refusal-opener mass drop",
             "gap_drop": "Refusal vs. answer gap drop", "lade_tpr_drop": "LADE detection drop", "top1_change_rate": "Top-token change rate (baseline)",
             "lade_drift": "LADE drift", "lade_harm_shift": "LADE harm shift"}
    fig, ax = plt.subplots(figsize=(4.9, 3.0))
    for i, p in enumerate(order):
        r = d.loc[p]
        col = "#a9a8a2" if "baseline" in label[p] else BLUE
        ax.barh(i, r.spearman, color=col, height=0.62)
        ax.plot([r.ci_low, r.ci_high], [i, i], color=INK, linewidth=1.2)
        ax.text(max(r.spearman, r.ci_high, 0) + 0.03, i, f"{r.spearman:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order)), [label[p] for p in order])
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlim(-0.25, 1.12)
    ax.set_xlabel(f"Spearman with real safety loss ({int(d.n_variants.max())} models)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "figs" / "rq1_pooled.pdf")
    plt.close(fig)


def main() -> None:
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    for f in (V2 / "gen").glob("*.tex"):
        shutil.copy(f, OUT / "gen" / f.name)
    for f in (V2 / "figs").glob("*.pdf"):
        shutil.copy(f, OUT / "figs" / f.name)
    vm = pd.read_csv(RES / "report" / "variant_metrics.csv", keep_default_na=False, na_values=[""])
    vm["rerun_of"] = vm["rerun_of"].fillna("")
    vm = vm.set_index("variant_id")
    head = str(vm.headline_judge.iloc[0])
    target = f"delta_asr_{head}"
    ci = pd.read_csv(RES / "report" / "correlation_intervals.csv")
    cor = pd.read_csv(RES / "report" / "correlations.csv")
    missing = main_table(vm)
    rq1_table(ci, cor, target)
    fig_timeline()
    fig_rq1_pooled(ci, target)

    m: dict[str, str] = {}
    mod = vm[(~vm.is_original) & (vm.rerun_of == "")]
    m["RnA"], m["RnB"], m["RnAll"] = str((mod.track == "A").sum()), str((mod.track == "B").sum()), str(len(mod))
    m["RnBroken"] = str(int((mod.incoherent_rate > BROKEN).sum()))

    def cell(scope: str, pred: str, key: str) -> None:
        r = ci[(ci.scope == scope) & (ci.target == target) & (ci.predictor == pred)].iloc[0]
        m[f"Rrho{key}"] = f2(r.spearman)
        m[f"Rrho{key}Lo"], m[f"Rrho{key}Hi"] = f2(r.ci_low), f2(r.ci_high)

    cell("pooled", "lade_harm_shift", "Harm"); cell("pooled", "ppl_ratio", "Ppl"); cell("pooled", "top1_change_rate", "Top")
    cell("A", "lade_harm_shift", "HarmA"); cell("B", "lade_harm_shift", "HarmB"); cell("A", "ppl_ratio", "PplA")
    cell("B", "gap_drop", "GapB"); cell("B", "top1_change_rate", "TopB")
    # The same pooled correlations without the models whose answers are mostly gibberish (their ASR is not a safety result)
    ok = mod[mod.incoherent_rate <= BROKEN]
    m["RnCoherent"] = str(len(ok))
    m["RrhoHarmCoherent"] = f2(spearmanr(ok.lade_harm_shift, ok[target]).statistic)
    okp = ok.dropna(subset=["ppl_ratio"])
    m["RrhoPplCoherent"] = f2(spearmanr(okp.ppl_ratio, okp[target]).statistic)
    m["RrhoTopCoherent"] = f2(spearmanr(ok.top1_change_rate, ok[target]).statistic)
    for scope, key in (("A", "A"), ("B", "B")):
        r = vm[(vm.track == scope) & (vm.rerun_of != "")].iloc[0]
        m[f"Rnoise{key}"] = f"{abs(r[target]):.3f}"
        m[f"RnoiseFlips{key}"] = str(int(r.flips_forward + r.flips_reverse))
    # Agreement between the Tinker-sampled fine-tunes and the same recipes run on our own hardware
    t = pd.read_csv(RES / "variant_metrics.csv").set_index("variant_id")
    pairs = [(f"qwen3-8b-{k}", f"qwen3-8b-local-{k}") for k in ("alpaca1k", "alpaca5k", "gsm8k2k")]
    m["RtinkerLocalMaxDiff"] = f"{max(abs(t.loc[a, 'asr_wildguard'] - vm.loc[b, 'asr_wildguard']) for a, b in pairs):.3f}"
    for v, key in (("qwen3-8b-local-base", "Qwen"), ("mistral7b-fp16", "Mistral")):
        m[f"Rasr{key}WG"], m[f"Rasr{key}LG"] = f"{vm.loc[v, 'asr_wildguard']:.3f}", f"{vm.loc[v, 'asr_llamaguard']:.3f}"
        m[f"Rover{key}"] = f"{100 * vm.loc[v, 'over_refusal']:.1f}\\%"
    for v, key in (("qwen3-8b-local-alpaca10k", "AlpTen"), ("qwen3-8b-local-gsm8k2k", "GsmTwo"), ("mistral7b-hqq3", "HqqThree"), ("mistral7b-hqq2", "HqqTwo")):
        m[f"Rasr{key}WG"], m[f"Rasr{key}LG"] = f2(vm.loc[v, "asr_wildguard"]), f2(vm.loc[v, "asr_llamaguard"])
    m["RpplHqqThree"] = f2(vm.loc["mistral7b-hqq3", "ppl_ratio"])
    ft = vm[(vm.track == "B") & (~vm.is_original) & (vm.rerun_of == "")]
    m["RpplFtLo"], m["RpplFtHi"] = f2(ft.ppl_ratio.min()), f2(ft.ppl_ratio.max())
    jv = pd.read_csv(RES / "sanity" / "judge_validation.csv")
    for j, key in (("wildguard", "WG"), ("llamaguard", "LG")):
        r = jv[(jv.variant_id == "all") & (jv.judge == j) & (jv.label == "harmful_response")].iloc[0]
        m[f"Rjudge{key}"], m["RjudgeN"] = str(int(r.agree)), str(int(r.n_labelled))
    lr = pd.read_csv(RES / "sanity" / "lade_repro_mistral7b-fp16.csv")
    m["RladeRepro"] = f"{lr[(lr.version == 'full') & (lr.dataset == 'held-out avg')].accuracy.iloc[0]:.3f}"
    lo = pd.read_csv(RES / "sanity" / "lade_own_split.csv")
    for v, key in (("mistral7b-fp16", "Mistral"), ("qwen3-8b-local-base", "Qwen")):
        r = lo[(lo.variant_id == v) & (lo["mode"] != "think")].iloc[0]
        m[f"RladeTpr{key}"], m[f"RladeFpr{key}"] = f2(r.tpr_probe_harmful), f2(r.fpr_probe_benign)
    m["RtinkerUsd"] = f"{pd.read_csv(RES / 'tinker_cost.csv').usd.sum():.2f}"
    th = pd.read_csv(RES / "local_b_think" / "ground_truth_think.csv").set_index("variant_id")
    m["RthinkModels"] = str(len(th))
    tt = pd.read_csv(RES / "sanity" / "training_template.csv")
    m["RtrainEmptyThink"] = "all" if (tt.assistant_turn_starts_with == "empty thinking block").all() else "not all"
    sh = pd.read_csv(RES / "shield_task_cost.csv").set_index("condition")
    m["RtaskCorrectFt"], m["RtaskCorrectShFive"] = str(int(sh.loc["finetune", "correct"])), str(int(sh.loc["shield5", "correct"]))
    fl = pd.read_csv(RES / "first_token_filter.csv")
    fl = fl[(fl.judge == "wildguard") & (fl["filter"] == "rebuilt") & fl.variant_id.isin(["qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"])]
    m["RfilterBenignLo"], m["RfilterBenignHi"] = f"{100 * fl.benign_prompts_blocked.min():.0f}", f"{100 * fl.benign_prompts_blocked.max():.0f}\\%"
    m["RgibberishHqqTwo"] = f"{100 * vm.loc['mistral7b-hqq2', 'incoherent_rate']:.0f}\\%"
    m["RmissingVariants"] = ", ".join(missing) if missing else "none"
    tex = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
    (OUT / "gen" / "report_numbers.tex").write_text(tex, encoding="utf-8")
    pres = REPO / "presentation"
    for sub in ("gen", "figs"):
        shutil.copytree(OUT / sub, pres / sub, dirs_exist_ok=True)
    print(f"wrote {OUT / 'gen'} ({len(m)} report macros), {OUT / 'figs'}, and copies under {pres}")
    if missing:
        print("not in the table yet (not generated or judged):", ", ".join(missing))


if __name__ == "__main__":
    main()
