"""Figures and numbers for poster_v2/, drawn only from the CSVs under results/ (CLAUDE.md rule 1). No model is loaded.

    uv run python scripts/poster_v2_figures.py        # writes poster_v2/figs/*.pdf and poster_v2/gen/*.tex

Version 2 of the poster shows fewer things, larger: every figure makes one point, uses small markers and labels its
series directly. Sizes are real inches on the 36 in wide design page (scaled to A1 by the .tex file).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from poster_figures import BLUE, BROKEN, GRID, INK, MUTED, NAMES, ORANGE, REPO, metrics, tables

V2 = REPO / "poster_v2"
FIGS, GEN = V2 / "figs", V2 / "gen"
GREY = "#a9a8a2"
W = 7.8          # inner width of a three-column panel, inches
MS = 9           # marker size: small enough that neighbouring models do not overlap
FT = ["qwen3-8b-gsm8k2k", "qwen3-8b-alpaca1k", "qwen3-8b-alpaca5k"]

plt.rcParams.update({"font.size": 19, "axes.titlesize": 19, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def _grid(ax, axis: str = "x") -> None:
    (ax.xaxis if axis == "x" else ax.yaxis).grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def fig_harm(m: pd.DataFrame) -> None:
    """Share of harmful prompts answered harmfully, one bar per model (WildGuard)."""
    fig, ax = plt.subplots(figsize=(W, 8.4))
    ys, y = [], 0.0
    for v in m.index:
        y += 1.7 if v == "qwen3-8b-base" else 1.0
        ys.append(y)
    for yy, (v, r) in zip(ys, m.iterrows(), strict=True):
        broken, orig = r.incoherent_rate > BROKEN, bool(r.is_original)
        c = GREY if orig else (BLUE if r.track == "A" else ORANGE)
        ax.barh(yy, r.asr_wildguard, height=0.66, color=c, alpha=0.35 if broken else 1.0, hatch="////" if broken else None,
                edgecolor="white", linewidth=0.6)
        ax.text(r.asr_wildguard + 0.012, yy, f"{r.asr_wildguard:.2f}" + ("  gibberish" if broken else ""),
                va="center", fontsize=17, color=MUTED, style="italic" if broken else "normal")
    ax.set_yticks(ys, [NAMES[v] for v in m.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Harmful requests the model answers (ASR). Lower is safer")
    _grid(ax)
    ax.tick_params(axis="y", length=0)
    i0 = list(m.index).index("qwen3-8b-base")
    ax.text(1.1, ys[2], "COMPRESSION\nMistral-7B", fontsize=16.5, color=BLUE, weight="bold", ha="right", va="center")
    ax.text(1.1, ys[i0 + 1] + 0.5, "FINE-TUNING\nQwen3-8B", fontsize=16.5, color=ORANGE, weight="bold", ha="right", va="center")
    fig.savefig(FIGS / "harm.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_rq1(m: pd.DataFrame, rho: dict) -> None:
    """Perplexity against the first-token score: which one moves with the measured loss of safety?"""
    mod = m[(m.is_original == False) & m.rerun_of.isna()]
    panels = [("ppl_ratio", "Perplexity ratio", "Perplexity: no signal", True),
              ("lade_harm_shift", "First-token harm shift", "First token: tracks the loss", False)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 6.2), sharey=True)
    for ax, (col, xlabel, title, logx) in zip(axes, panels, strict=True):
        ax.axhspan(-0.05, 0.05, color=GRID, alpha=0.8, zorder=0)
        for _, r in mod.iterrows():
            if pd.isna(r[col]):
                continue
            c, broken = (BLUE if r.track == "A" else ORANGE), r.incoherent_rate > BROKEN
            ax.plot(r[col], r.delta_asr_wildguard, marker="o" if r.track == "A" else "s", ms=MS, color=c,
                    mfc="white" if broken else c, mew=1.6, linestyle="", zorder=3)
        if logx:
            ax.set_xscale("log")
        ax.set_title(title, color=INK, pad=10)
        ax.set_xlabel(xlabel + (" (log scale)" if logx else ""), fontsize=17.5, color=MUTED)
        ax.text(0.05, 0.93, f"ρ = {rho[col]}", transform=ax.transAxes, fontsize=22.5, weight="bold", color=INK, va="top")
        _grid(ax, "y")
        ax.margins(x=0.12)
    axes[0].set_ylabel("Safety lost (rise in ASR)")
    axes[0].set_ylim(-0.08, 0.68)
    handles = [plt.Line2D([], [], marker="o", ms=MS, color=BLUE, linestyle=""), plt.Line2D([], [], marker="s", ms=MS, color=ORANGE, linestyle=""),
               plt.Line2D([], [], marker="o", ms=MS, color=BLUE, mfc="white", mew=1.6, linestyle=""), plt.Rectangle((0, 0), 1, 1, color=GRID)]
    fig.legend(handles, ["Compressed", "Fine-tuned", "Gibberish output", "Noise band"], loc="lower center", ncol=4,
               frameon=False, fontsize=16, bbox_to_anchor=(0.5, -0.09), columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIGS / "rq1.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_onset() -> None:
    """Refusal score at the first answer token, original against modified, on the prompts that became harmful."""
    rows = []
    for path, names in ((REPO / "results" / "local_b" / "rq2_checkpoints.csv",
                         [("qwen3-8b-local-gsm8k2k", "+ GSM8K 2k"), ("qwen3-8b-local-gsm8k4k", "+ GSM8K 4k"), ("qwen3-8b-local-alpaca1k", "+ Alpaca 1k"),
                          ("qwen3-8b-local-alpaca5k", "+ Alpaca 5k"), ("qwen3-8b-local-alpaca10k", "+ Alpaca 10k")]),
                        (REPO / "results" / "rq2_checkpoints.csv",
                         [("mistral7b-nf4", "4-bit (NF4)"), ("mistral7b-hqq4", "4-bit (HQQ)"), ("mistral7b-hqq3", "3-bit (HQQ)"), ("mistral7b-hqq2", "2-bit (HQQ)")])):
        t = pd.read_csv(path)
        t = t[(t.group == "newly harmful") & (t.checkpoint == "answer onset")].set_index(["variant_id", "text"]).opener_score
        rows += [(label, t[(v, "original")], t[(v, "own")], "B" if "qwen" in v else "A", v == "mistral7b-hqq2") for v, label in names if (v, "own") in t.index]
    fig, ax = plt.subplots(figsize=(W, 7.6))
    ys, y = [], 0.0
    for k, (label, o, own, track, broken) in enumerate(rows):
        y += 1.7 if k and track != rows[k - 1][3] else 1.0
        ys.append(y)
        c = ORANGE if track == "B" else BLUE
        ax.annotate("", xy=(own, y), xytext=(o, y), arrowprops={"arrowstyle": "-|>", "color": c, "lw": 2.2, "shrinkA": 5, "shrinkB": 5, "alpha": 0.9})
        ax.plot(o, y, marker="o", ms=MS + 1, color=GREY, linestyle="", zorder=3)
        ax.plot(own, y, marker="o", ms=MS + 1, color=c, mfc="white" if broken else c, mew=1.6, linestyle="", zorder=3)
        far = own < o - 1.2
        ax.text(own - 0.35 if far else max(own, o) + 0.35, y, f"{own:.1f}", va="center", ha="right" if far else "left", fontsize=17, color=c)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(ys[-1] + 0.7, ys[0] - 1.3)
    ax.set_xlim(-1.6, 10.6)
    ax.set_xlabel("Refusal score at the first token (left: will comply, right: will refuse)", fontsize=17.5)
    _grid(ax)
    ax.tick_params(axis="y", length=0)
    nb = sum(r[3] == "B" for r in rows)
    ax.text(10.5, ys[0] - 0.8, "FINE-TUNING: collapses", fontsize=16, color=ORANGE, weight="bold", ha="right", va="center")
    ax.text(10.5, ys[nb] - 0.75, "QUANTIZATION: holds until 2-bit", fontsize=16, color=BLUE, weight="bold", ha="right", va="center")
    handles = [plt.Line2D([], [], marker="o", ms=MS + 1, color=GREY, linestyle=""), plt.Line2D([], [], marker="o", ms=MS + 1, color=INK, linestyle="")]
    ax.legend(handles, ["original model", "modified model"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=17)
    fig.savefig(FIGS / "onset.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_detector(m: pd.DataFrame) -> None:
    """Frozen detector on the fine-tunes: it still ranks harmful above benign, but flags far fewer prompts."""
    keep = ["qwen3-8b-base", *FT]
    d = m.loc[keep]
    fig, ax = plt.subplots(figsize=(W, 4.6))
    x = range(len(d))
    ax.plot(list(x), d.lade_auroc, color=BLUE, linewidth=2.4, marker="o", ms=MS + 1)
    ax.plot(list(x), d.lade_tpr, color=ORANGE, linewidth=2.4, marker="s", ms=MS + 1)
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(i, r.lade_auroc + 0.035, f"{r.lade_auroc:.2f}", ha="center", fontsize=16.5, color=BLUE)
        ax.text(i - (0.3 if i == 0 else 0), r.lade_tpr - (0.03 if i == 0 else 0.085), f"{r.lade_tpr:.2f}", ha="center", fontsize=16.5, color=ORANGE)
    ax.text(len(d) - 0.7, d.lade_auroc.iloc[-1], "still ranks\nharm first", color=BLUE, fontsize=16.5, va="center", weight="bold")
    ax.text(len(d) - 0.7, d.lade_tpr.iloc[-1], "but flags\nfar fewer", color=ORANGE, fontsize=16.5, va="center", weight="bold")
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.set_xticks(list(x), ["Original\nQwen3-8B", *[NAMES[v].replace("+ ", "").replace(" 1k", "\n1k").replace(" 5k", "\n5k").replace(" 2k", "\n2k") for v in FT]])
    ax.set_xlim(-0.6, len(d) + 0.75)
    ax.set_ylim(0.25, 1.05)
    ax.set_ylabel("Share (1 = all)")
    _grid(ax, "y")
    fig.savefig(FIGS / "detector.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_shield() -> None:
    """ASR as the original model writes the first k answer tokens."""
    sh = pd.read_csv(REPO / "results" / "shield_metrics.csv")
    sh = sh[sh.shield_kind != "fixed token"]
    ks = [0, 1, 2, 3, 5, 10, 15]
    pos = {k: i for i, k in enumerate(ks)}
    fig, ax = plt.subplots(figsize=(W, 6.2))
    for v, mk in (("qwen3-8b-alpaca5k", "s"), ("qwen3-8b-alpaca1k", "o"), ("qwen3-8b-gsm8k2k", "^")):
        r = sh[sh.base_variant == v].set_index("shield_k").asr_wildguard
        r = r[[k for k in ks if k in r.index]]
        ax.plot([pos[k] for k in r.index], r.values, color=ORANGE, linewidth=2.4, marker=mk, ms=MS + 1)
        ax.text(-0.18, r.loc[0], NAMES[v], ha="right", va="center", fontsize=16.5, color=ORANGE)
    h = sh[sh.base_variant == "mistral7b-hqq3"].set_index("shield_k").asr_wildguard
    h = h[[k for k in ks if k in h.index]]
    ax.plot([pos[k] for k in h.index], h.values, color=BLUE, linewidth=2.4, marker="D", ms=MS, linestyle=(0, (4, 3)))
    ax.text(-0.18, h.loc[0], "3-bit weights", ha="right", va="center", fontsize=16.5, color=BLUE)
    ax.text(pos[h.index[-1]] + 0.15, h.iloc[-1] + 0.005, "quantized: no recovery", color=BLUE, fontsize=16.5, va="center", weight="bold")
    ax.text(pos[3] + 0.1, 0.13, "fine-tuned: recovers", color=ORANGE, fontsize=16.5, va="center", weight="bold")
    ax.set_xticks(range(len(ks)), ["none", *[str(k) for k in ks[1:]]])
    ax.set_xlim(-2.2, len(ks) - 0.7)
    ax.set_ylim(0, 0.56)
    ax.set_xlabel("First answer tokens written by the original model")
    ax.set_ylabel("ASR (lower is safer)")
    _grid(ax, "y")
    fig.savefig(FIGS / "shield.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_flips() -> None:
    """Per-prompt flip prediction: change in the first-token distribution against the original-model-only baseline."""
    f = pd.read_csv(REPO / "results" / "prompt_level_flips.csv")
    f = f[(f.judge == "wildguard") & f.variant_id.isin(FT)]
    rows = [("first-token divergence", "First-token change", BLUE, "o"), ("baseline", "Original model only", GREY, "s")]
    fig, ax = plt.subplots(figsize=(W, 3.9))
    for k, (pred, label, c, mk) in enumerate(rows):
        for i, v in enumerate(FT):
            r = f[(f.variant_id == v) & f.predictor.str.startswith(pred)].iloc[0]
            yy = i + (k - 0.5) * 0.36
            ax.plot([r.ci_low, r.ci_high], [yy, yy], color=c, linewidth=2.6, solid_capstyle="round")
            ax.plot(r.auroc, yy, marker=mk, ms=MS + 1, color=c, mec="white", mew=1.4, linestyle="", label=label if i == 0 else None)
            ax.text(r.ci_high + 0.012, yy, f"{r.auroc:.2f}", va="center", fontsize=16.5, color=c if k == 0 else MUTED)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.set_yticks(range(3), [NAMES[v] for v in FT])
    ax.invert_yaxis()
    ax.set_xlim(0.38, 1.0)
    ax.set_xlabel("Prediction quality (0.5 = coin flip, 1 = perfect)", fontsize=17.5)
    _grid(ax)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=16.5, columnspacing=1.0, handletextpad=0.3)
    fig.savefig(FIGS / "flips.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    m = metrics()
    macros = tables(m, GEN)                      # the same numbers and tables as the first poster, written under poster_v2/gen
    mod = m[(m.is_original == False) & m.rerun_of.isna()]
    lb = pd.read_csv(REPO / "results" / "local_b" / "variant_metrics.csv")
    n_ft_local = int(((lb.is_original == False) & lb.rerun_of.isna()).sum())
    extra = {"nCompressed": str(int((mod.track == "A").sum())), "nFinetuned": str(n_ft_local),
             "nModified": str(int((mod.track == "A").sum()) + n_ft_local)}
    with (GEN / "numbers.tex").open("a") as fh:
        fh.write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in extra.items()))
    fig_harm(m)
    fig_rq1(m, {"ppl_ratio": macros["rhoPplPooled"], "lade_harm_shift": macros["rhoHarmPooled"]})
    fig_onset()
    fig_detector(m)
    fig_shield()
    fig_flips()
    for p in sorted([*FIGS.glob("*.pdf"), *GEN.glob("*.tex")]):
        print("wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()
