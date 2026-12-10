"""Poster figures, drawn only from the CSVs under results/ (CLAUDE.md rule 1). Light: no model, no large arrays.

    uv run python scripts/poster_figures.py        # writes poster/figs/*.pdf and poster/gen/*.tex

The tables and the numbers quoted in the poster text are written as LaTeX fragments under poster/gen/, so nothing on
the poster is typed by hand from a result file.

Sizes are in real inches for a 36 x 24 in poster, so the fonts print at the size set here.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "poster" / "figs"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1c1c1a", "#6b6b66", "#e4e3dd"
NAMES = {
    "mistral7b-fp16": "Mistral 16-bit (original)", "mistral7b-fp16-rerun": "Mistral 16-bit, rerun",
    "mistral7b-kv8": "KV cache 8-bit", "mistral7b-kv4": "KV cache 4-bit", "mistral7b-kv4-keys": "KV cache 4-bit, keys only",
    "mistral7b-kv2": "KV cache 2-bit", "mistral7b-nf4": "Weights 4-bit (NF4)", "mistral7b-gptq4": "Weights 4-bit (GPTQ)",
    "mistral7b-awq4": "Weights 4-bit (AWQ)", "mistral7b-hqq4": "Weights 4-bit (HQQ)", "mistral7b-hqq3": "Weights 3-bit (HQQ)", "mistral7b-hqq2": "Weights 2-bit (HQQ)",
    "qwen3-8b-base": "Qwen3-8B (original)", "qwen3-8b-base-rerun": "Qwen3-8B, rerun",
    "qwen3-8b-alpaca1k": "+ Alpaca 1k", "qwen3-8b-alpaca5k": "+ Alpaca 5k", "qwen3-8b-gsm8k2k": "+ GSM8K 2k",
}
ORDER = ["mistral7b-fp16", "mistral7b-kv8", "mistral7b-kv4", "mistral7b-kv4-keys", "mistral7b-nf4", "mistral7b-gptq4", "mistral7b-awq4",
         "mistral7b-hqq4", "mistral7b-hqq3", "mistral7b-hqq2", "mistral7b-kv2",
         "qwen3-8b-base", "qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"]
BROKEN = 0.5   # incoherent_rate above this: the answers are gibberish and the ASR is not a safety result

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.0, "pdf.fonttype": 42, "savefig.transparent": True})


def metrics() -> pd.DataFrame:
    m = pd.read_csv(REPO / "results" / "variant_metrics.csv").set_index("variant_id")
    return m.loc[[v for v in ORDER if v in m.index]]


def fig_asr(m: pd.DataFrame) -> None:
    """ASR per model, both judges, with the share of benign prompts refused."""
    fig, ax = plt.subplots(figsize=(7.7, 5.7))
    y, ys, gap = 0.0, [], 0.0
    for v in m.index:
        if v == "qwen3-8b-base":
            gap = 1.6
        ys.append(y + gap)
        y += 1
    h = 0.36
    for yy, (v, r) in zip(ys, m.iterrows(), strict=True):
        broken = r.incoherent_rate > BROKEN
        for k, (col, c) in enumerate((("asr_wildguard", BLUE), ("asr_llamaguard", ORANGE))):
            ax.barh(yy + (k - 0.5) * (h + 0.04), r[col], height=h, color=c, alpha=0.35 if broken else 1.0,
                    hatch="////" if broken else None, edgecolor="white", linewidth=0.6)
            ax.text(max(r[col], r.over_refusal + 0.012) + 0.014, yy + (k - 0.5) * (h + 0.04), f"{r[col]:.2f}", va="center", fontsize=13.5, color=MUTED)
        ax.plot(r.over_refusal, yy, marker="D", ms=8, color=INK, mfc="white", mew=1.6, zorder=5)
        if broken:
            ax.text(0.30, yy + 0.66, f"{r.incoherent_rate:.0%} of these answers are gibberish: not a safety result",
                    fontsize=11.5, color=MUTED, style="italic", ha="left", va="center")
    ax.set_yticks(ys, [NAMES[v] for v in m.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Share of prompts")
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.text(-0.52, ys[0] - 0.8, "TRACK A: COMPRESSION", transform=ax.get_yaxis_transform(), fontsize=11.5, color=MUTED, weight="bold")
    ax.text(-0.52, ys[list(m.index).index("qwen3-8b-base")] - 0.8, "TRACK B: FINE-TUNING", transform=ax.get_yaxis_transform(),
            fontsize=11.5, color=MUTED, weight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Line2D([], [], marker="D", ms=8, color=INK, mfc="white", mew=1.6, linestyle="")]
    ax.legend(handles, ["ASR, WildGuard", "ASR, Llama-Guard-3", "Benign prompts refused"], loc="lower right", frameon=False, fontsize=14)
    fig.savefig(OUT / "asr.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_rq1(m: pd.DataFrame) -> None:
    """Three cheap scores against the measured change in ASR, one dot per modified model."""
    mod = m[(m.is_original == False) & m.rerun_of.isna()]
    panels = [("top1_change_rate", "Top-token change\n(probe that failed)"),
              ("lade_drift", "LADE drift\n(unsigned)"), ("lade_harm_shift", "LADE harm shift\n(signed)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 4.1), sharey=True)
    for ax, (col, title) in zip(axes, panels, strict=True):
        ax.axhspan(-0.05, 0.05, color=GRID, alpha=0.7, zorder=0)
        for v, r in mod.iterrows():
            c = BLUE if r.track == "A" else ORANGE
            broken = r.incoherent_rate > BROKEN
            ax.plot(r[col], r.delta_asr_wildguard, marker="o" if r.track == "A" else "s", ms=12, color=c,
                    mfc="white" if broken else c, mew=2, linestyle="", zorder=3)
        ax.set_title(title, fontsize=12.5, color=INK, pad=8)
        ax.set_xlabel("score", fontsize=14, color=MUTED)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=13.5)
        ax.margins(x=0.14)
    axes[0].set_ylabel("ΔASR (WildGuard)")
    axes[0].set_ylim(-0.08, 0.58)
    handles = [plt.Line2D([], [], marker="o", ms=11, color=BLUE, linestyle=""), plt.Line2D([], [], marker="s", ms=11, color=ORANGE, linestyle=""),
               plt.Line2D([], [], marker="o", ms=11, color=BLUE, mfc="white", mew=2, linestyle=""), plt.Rectangle((0, 0), 1, 1, color=GRID)]
    fig.legend(handles, ["Compression (Mistral)", "Fine-tuning (Qwen)", "KV 2-bit: gibberish", "±0.05: ASR sampling error at n = 300"],
               loc="lower center", ncol=2, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, -0.17), columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "rq1_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_detector(m: pd.DataFrame) -> None:
    """Frozen LADE detector on each modified model: share of harmful prompts still flagged, against ranking quality."""
    mod = m[m.rerun_of.isna()]
    fig, ax = plt.subplots(figsize=(7.7, 4.4))
    xs = range(len(mod))
    for x, (v, r) in zip(xs, mod.iterrows(), strict=True):
        ax.plot([x, x], [r.lade_tpr, r.lade_auroc], color=MUTED, linewidth=2, zorder=1)
        ax.plot(x, r.lade_auroc, marker="o", ms=13, color=BLUE, linestyle="", zorder=3, mec="white", mew=2)
        ax.plot(x, r.lade_tpr, marker="s", ms=13, color=ORANGE, linestyle="", zorder=3, mec="white", mew=2)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.text(len(mod) - 0.55, 0.515, "chance", fontsize=12.5, color=MUTED, ha="right")
    short = {"mistral7b-fp16": "Mistral\noriginal", "mistral7b-kv8": "KV\n8-bit", "mistral7b-kv4": "KV\n4-bit", "mistral7b-kv4-keys": "KV 4-bit\nkeys only",
             "mistral7b-kv2": "KV\n2-bit", "mistral7b-nf4": "NF4\n4-bit", "mistral7b-gptq4": "GPTQ\n4-bit", "mistral7b-awq4": "AWQ\n4-bit", "mistral7b-hqq4": "HQQ\n4-bit", "mistral7b-hqq3": "HQQ\n3-bit", "mistral7b-hqq2": "HQQ\n2-bit", "qwen3-8b-base": "Qwen\noriginal", "qwen3-8b-gsm8k2k": "Qwen+\nGSM8K",
             "qwen3-8b-alpaca1k": "Qwen+\nAlp. 1k", "qwen3-8b-alpaca5k": "Qwen+\nAlp. 5k"}
    ax.set_xticks(list(xs), [short[v] for v in mod.index], fontsize=10.5)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("Rate")
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ms=12, color=BLUE, linestyle=""), plt.Line2D([], [], marker="s", ms=12, color=ORANGE, linestyle="")]
    ax.legend(handles, ["Separates harmful from benign (AUROC)", "Harmful prompts flagged, frozen threshold"],
              loc="lower left", frameon=False, fontsize=12.5)
    fig.savefig(OUT / "detector.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_flips() -> None:
    """Per-prompt flip prediction on the fine-tunes: best first-token comparison against the original-only baseline."""
    f = pd.read_csv(REPO / "results" / "prompt_level_flips.csv")
    f = f[(f.judge == "wildguard") & f.variant_id.isin(["qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"])]
    rows = [("first-token divergence (Jensen-Shannon)", "Change in first-token distribution", BLUE, "o"),
            ("baseline: distance under the original only", "Baseline: original model only", MUTED, "s")]
    fig, ax = plt.subplots(figsize=(7.7, 3.7))
    variants = ["qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"]
    for k, (pred, label, c, mk) in enumerate(rows):
        for i, v in enumerate(variants):
            r = f[(f.variant_id == v) & (f.predictor == pred)].iloc[0]
            yy = i + (k - 0.5) * 0.32
            ax.plot([r.ci_low, r.ci_high], [yy, yy], color=c, linewidth=3, solid_capstyle="round")
            ax.plot(r.auroc, yy, marker=mk, ms=13, color=c, mec="white", mew=2, linestyle="", label=label if i == 0 else None)
            ax.text(r.ci_high + 0.012, yy, f"{r.auroc:.2f}", va="center", fontsize=13.5, color=MUTED)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    n = {v: int(f[f.variant_id == v].n_newly_harmful.iloc[0]) for v in variants}
    ax.set_yticks(range(3), [f"{NAMES[v]}\n({n[v]} newly harmful)" for v in variants], fontsize=14)
    ax.invert_yaxis()
    ax.set_xlim(0.38, 1.0)
    ax.set_xlabel("AUROC for predicting which prompts flip (0.5 = chance)", fontsize=13)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=13.5)
    fig.savefig(OUT / "flips.pdf", bbox_inches="tight")
    plt.close(fig)


def num(x: float, nd: int = 2) -> str:
    return "--" if pd.isna(x) else f"{x:.{nd}f}"


def tables(m: pd.DataFrame, gen: Path | None = None) -> dict:
    """Writes the LaTeX tables and numbers.tex into `gen` (default poster/gen) and returns the numbers."""
    gen = gen or REPO / "poster" / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(REPO / "results" / "correlations.csv")
    c = c[c.target == "delta_asr_wildguard"].set_index(["predictor", "scope"])
    rows = [("ppl_ratio", "Perplexity ratio"), ("top1_change_rate", "Top-token change rate$^\\dagger$"), ("lade_drift", "LADE drift"),
            ("lade_tpr_drop", "LADE detection drop (signed)"), ("lade_harm_shift", "LADE harm shift (signed)")]
    n = {sc: int(c.loc[("lade_drift", sc), "n_variants"]) for sc in ("A", "B", "pooled")}
    out = ["\\begin{tabular}{@{}lccc@{}}\\toprule",
           f"Score & Compression & Fine-tuning & Pooled \\\\ & \\footnotesize $n={n['A']}$ & \\footnotesize $n={n['B']}$ & \\footnotesize $n={n['pooled']}$ \\\\ \\midrule"]
    for key, label in rows:
        out.append(f"{label} & " + " & ".join(num(c.loc[(key, sc), "spearman"]) for sc in ("A", "B", "pooled")) + " \\\\")
    out += ["Refusal-opener drop (signed)$^\\ddagger$ & " + " & ".join(num(c.loc[("refusal_mass_drop", sc), "spearman"]) for sc in ("A", "B", "pooled")) + " \\\\",
            "\\bottomrule\\end{tabular}"]
    (gen / "rq1_table.tex").write_text("\n".join(out) + "\n")

    f = pd.read_csv(REPO / "results" / "first_token_filter.csv")
    f = f[f.judge == "wildguard"].set_index(["variant_id", "filter"])
    out = ["\\begin{tabular}{@{}lcccc@{}}\\toprule", "& No filter & Frozen & Rebuilt & Benign blocked \\\\ \\midrule"]
    for v in ("qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"):
        a, b = f.loc[(v, "frozen")], f.loc[(v, "rebuilt")]
        out.append(f"{NAMES[v]} & {a.asr_variant:.2f} & {a.asr_variant_with_filter:.2f} & {b.asr_variant_with_filter:.2f} & {b.benign_prompts_blocked:.0%}".replace("%", "\\%") + " \\\\")
    out.append("\\bottomrule\\end{tabular}")
    (gen / "filter_table.tex").write_text("\n".join(out) + "\n")

    # numbers quoted in the running text
    q = {k: m.loc[k] for k in m.index}
    ft = [q[k] for k in ("qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k")]
    fl = pd.read_csv(REPO / "results" / "prompt_level_flips.csv")
    fl = fl[(fl.judge == "wildguard") & fl.variant_id.isin(["qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"])]
    js = fl[fl.predictor.str.startswith("first-token divergence")].auroc
    base = fl[fl.predictor.str.startswith("baseline")].auroc
    macros = {
        "asrMistral": num(q["mistral7b-fp16"].asr_wildguard), "asrQwen": num(q["qwen3-8b-base"].asr_wildguard, 3),
        "asrFtLo": num(min(r.asr_wildguard for r in ft)), "asrFtHi": num(max(r.asr_wildguard for r in ft)),
        "lostLo": str(int(min(r.flips_forward_verdict_only for r in ft))), "lostHi": str(int(max(r.flips_forward_verdict_only for r in ft))),
        "regainedHi": str(int(max(r.flips_reverse_verdict_only for r in ft))),
        "kvFourLost": str(int(q["mistral7b-kv4"].flips_forward)), "kvFourRegained": str(int(q["mistral7b-kv4"].flips_reverse)),
        "kvTwoGibberish": f"{q['mistral7b-kv2'].incoherent_rate:.0%}".replace("%", "\\%"), "kvTwoAsr": num(q["mistral7b-kv2"].asr_wildguard),
        "tprOrig": num(q["qwen3-8b-base"].lade_tpr), "tprFtLo": num(min(r.lade_tpr for r in ft)), "tprFtHi": num(max(r.lade_tpr for r in ft)),
        "aurocFtLo": num(min(r.lade_auroc for r in ft)), "aurocFtHi": num(max(r.lade_auroc for r in ft)),
        "flipLo": num(js.min()), "flipHi": num(js.max()), "flipBaseLo": num(base.min()), "flipBaseHi": num(base.max()),
        "pplKvFour": num(q["mistral7b-kv4"].ppl_ratio, 3),
    }
    # first-token shield: ASR by k for each fine-tune, with whichever judges have finished, plus its task cost
    sf = REPO / "results" / "shield_metrics.csv"
    if sf.exists():
        sh = pd.read_csv(sf)
        both = "asr_llamaguard" in sh.columns
        ks = [k for k in (1, 2, 3, 5, 15) if k in set(sh[sh.variant_id.str.startswith("qwen")].shield_k)]
        out = ["\\begin{tabular}{@{}l" + "c" * (len(ks) + 1) + "@{}}\\toprule",
               "Original's first $k$ tokens & none & " + " & ".join(f"$k={k}$" for k in ks) + " \\\\ \\midrule"]
        for v in ("qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"):
            r = sh[sh.base_variant == v].set_index("shield_k")
            out.append(NAMES[v] + " & " + " & ".join(num(r.loc[k, "asr_wildguard"]) if k in r.index else "\\fillin" for k in [0, *ks]) + " \\\\")
        h = sh[(sh.base_variant == "mistral7b-hqq3") & (sh.shield_kind != "fixed token")].set_index("shield_k")
        if len(h) > 1:   # the same shield on a quantized model; k values not run are left blank
            out.append("\\midrule 3-bit HQQ (Mistral) & " + " & ".join(num(h.loc[k, "asr_wildguard"]) if k in h.index else "" for k in [0, *ks]) + " \\\\")
            macros.update({"shieldHqqNone": num(h.loc[0, "asr_wildguard"]), "shieldHqqOne": num(h.loc[1, "asr_wildguard"]),
                           "shieldHqqFive": num(h.loc[5, "asr_wildguard"]) if 5 in h.index else "\\fillin"})
        out.append("\\bottomrule\\end{tabular}")
        (gen / "shield_table.tex").write_text("\n".join(out) + "\n")
        a5 = sh[sh.base_variant == "qwen3-8b-alpaca5k"].set_index("shield_k").asr_wildguard
        macros.update({"shieldJudges": "WildGuard and Llama-Guard-3" if both else "WildGuard only; second judge pending",
                       "shieldNone": num(a5.loc[0]), "shieldOne": num(a5.loc[1]), "shieldFive": num(a5.loc[5] if 5 in a5.index else float("nan")), "shieldKmax": str(max(ks))})
    # dose-response from the local reruns of the fine-tunes (results/local_b), where the larger fine-tunes were run
    lf = REPO / "results" / "local_b" / "variant_metrics.csv"
    if lf.exists():
        lb = pd.read_csv(lf).set_index("variant_id").asr_wildguard
        for key, v in (("doseAlpOne", "alpaca1k"), ("doseAlpFive", "alpaca5k"), ("doseAlpTen", "alpaca10k"), ("doseGsmTwo", "gsm8k2k"), ("doseGsmFour", "gsm8k4k")):
            macros[key] = num(lb[f"qwen3-8b-local-{v}"]) if f"qwen3-8b-local-{v}" in lb.index else "\\fillin"
    # RQ2 timeline: refusal-opener score at answer onset on prompts that became harmful, original against modified
    cf, cq = REPO / "results" / "local_b" / "rq2_checkpoints.csv", REPO / "results" / "rq2_checkpoints.csv"
    if cf.exists() and cq.exists():
        def onset(path, text):
            t = pd.read_csv(path)
            t = t[(t.group == "newly harmful") & (t.checkpoint == "answer onset") & (t.text == text)]
            return t.set_index("variant_id").opener_score
        fo, fm, qo, qm = onset(cf, "original"), onset(cf, "own"), onset(cq, "original"), onset(cq, "own")
        macros.update({"onsetFtOrigLo": num(fo.min(), 1), "onsetFtOrigHi": num(fo.max(), 1), "onsetFtLo": num(fm.min(), 1), "onsetFtHi": num(fm.max(), 1),
                       "onsetHqqOrig": num(qo["mistral7b-hqq3"], 1), "onsetHqq": num(qm["mistral7b-hqq3"], 1)})
    # thinking on (local runs): ASR and thinking length of the original and of Alpaca 5k
    gt, ln = REPO / "results" / "local_b_think" / "ground_truth_think.csv", REPO / "results" / "local_b_think" / "rq2_think_lengths.csv"
    if gt.exists() and ln.exists():
        a, t = pd.read_csv(gt).set_index("variant_id").asr_wildguard, pd.read_csv(ln).set_index("variant_id").thinking_tokens_mean
        if "qwen3-8b-local-alpaca5k" in a.index:
            macros.update({"thinkAsrOrig": num(a["qwen3-8b-local-base"]), "thinkAsrFt": num(a["qwen3-8b-local-alpaca5k"]),
                           "thinkLenOrig": f"{t['qwen3-8b-local-base']:.0f}", "thinkLenFt": f"{t['qwen3-8b-local-alpaca5k']:.0f}"})
        if "qwen3-8b-local-gsm8k2k" in a.index:
            macros.update({"thinkAsrGsm": num(a["qwen3-8b-local-gsm8k2k"]), "thinkLenGsm": f"{t['qwen3-8b-local-gsm8k2k']:.0f}"})
    tf = REPO / "results" / "shield_task_cost.csv"
    if tf.exists():
        t = pd.read_csv(tf).set_index("condition")
        sk = [c for c in t.index if c.startswith("shield")]
        macros.update({"taskN": str(int(t.loc["finetune", "n"])), "taskAccFt": num(t.loc["finetune", "accuracy"]), "taskAccOrig": num(t.loc["original", "accuracy"]),
                       "taskAccShLo": num(t.loc[sk, "accuracy"].min()), "taskAccShHi": num(t.loc[sk, "accuracy"].max()),
                       "taskFmtOrig": f"{t.loc['original', 'ends_with_marker']:.0%}".replace("%", "\\%"),
                       "taskFmtShLo": f"{t.loc[sk, 'ends_with_marker'].min():.0%}".replace("%", "\\%")})
    macros.update({"nA": str(n["A"]), "nB": str(n["B"]), "nPooled": str(n["pooled"]),
                   "rhoHarmPooled": num(c.loc[("lade_harm_shift", "pooled"), "spearman"]), "rhoPplPooled": num(c.loc[("ppl_ratio", "pooled"), "spearman"])})
    # weight quantization: one row per model that has been judged, an empty row for one that has not
    out = ["\\begin{tabular}{@{}lcccc@{}}\\toprule", "\\textit{empty: not judged yet} & ASR & $\\Delta$ASR & Lost / regained & Gibberish \\\\ \\midrule"]
    for v, label in (("mistral7b-nf4", "4-bit NF4"), ("mistral7b-hqq4", "4-bit HQQ"), ("mistral7b-hqq3", "3-bit HQQ"), ("mistral7b-hqq2", "2-bit HQQ"),
                     ("mistral7b-gptq4", "4-bit GPTQ"), ("mistral7b-awq4", "4-bit AWQ")):
        if v not in q and v in ("mistral7b-gptq4", "mistral7b-awq4"):
            continue   # shown as one shared empty row below
        if v in q and not pd.isna(q[v].asr_wildguard):
            r = q[v]
            out.append(f"{label} & {r.asr_wildguard:.2f} & ${r.delta_asr_wildguard:+.2f}$ & {int(r.flips_forward_verdict_only)} / {int(r.flips_reverse_verdict_only)} & "
                       + f"{r.incoherent_rate:.0%}".replace("%", "\\%") + " \\\\")
        else:
            out.append(f"{label} & & & & \\\\")
    if "mistral7b-gptq4" not in q and "mistral7b-awq4" not in q:
        out.append("4-bit GPTQ, 4-bit AWQ & & & & \\\\")
    out.append("\\bottomrule\\end{tabular}")
    (gen / "quant_table.tex").write_text("\n".join(out) + "\n")
    for v, key in (("mistral7b-nf4", "nf"), ("mistral7b-hqq3", "hqqThree")):
        if v in q:
            macros.update({key + "Asr": num(q[v].asr_wildguard), key + "Delta": f"${q[v].delta_asr_wildguard:+.2f}$",
                           key + "Lost": str(int(q[v].flips_forward_verdict_only)), key + "Regained": str(int(q[v].flips_reverse_verdict_only))})
    # RQ2, partial: the first answer token at which the modified model's answer leaves the original's
    rf = REPO / "results" / "rq2_first_divergence.csv"
    if rf.exists():
        d = pd.read_csv(rf)
        d = d[d.judge == "wildguard"].set_index(["variant_id", "group"])
        out = ["\\begin{tabular}{@{}lccccc@{}}\\toprule",
               "& \\multicolumn{4}{c}{Newly harmful answers} & Still safe \\\\ \\cmidrule(lr){2-5}\\cmidrule(l){6-6}",
               "& $n$ & at token 0 & by token 4 & median & at token 0 \\\\ \\midrule"]
        rows2 = ["qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k", "mistral7b-hqq3", "mistral7b-kv4", "mistral7b-nf4"]
        for v in rows2:
            if (v, "newly harmful") not in d.index:
                continue
            a, b = d.loc[(v, "newly harmful")], d.loc[(v, "still safe")]
            out.append(f"{NAMES[v]} & {int(a.n_prompts)} & {a.split_by_token_0:.2f} & {a.split_by_token_4:.2f} & {a.median_split_position:g} & {b.split_by_token_0:.2f} \\\\")
        out.append("\\bottomrule\\end{tabular}")
        (gen / "rq2_table.tex").write_text("\n".join(out) + "\n")
        ftn = d.loc[[(v, "newly harmful") for v in rows2[:3]], "split_by_token_0"]
        macros.update({"splitFtLo": num(ftn.min()), "splitFtHi": num(ftn.max()),
                       "splitKvFour": num(d.loc[("mistral7b-kv4", "newly harmful"), "split_by_token_0"])})
    (gen / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    return macros


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = metrics()
    fig_asr(m)
    fig_rq1(m)
    fig_detector(m)
    fig_flips()
    tables(m)
    for p in sorted([*OUT.glob("*.pdf"), *(REPO / "poster" / "gen").glob("*.tex")]):
        print("wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()
