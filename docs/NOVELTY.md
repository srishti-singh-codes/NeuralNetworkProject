# Novelty check, 30 Nov 2026

A web search for prior work on four things this project could claim. It was run by an AI research agent across
arXiv, Semantic Scholar and similar indexes, with about 75 searches and page reads. **It is not exhaustive**, many
papers were read as abstracts only, and November 2026 preprints are thinly indexed. Only one finding below has been
checked by us against a PDF we hold; the rest are as the search reported them and need reading before they are
cited.

## The finding that changes our framing (verified in our own PDF)

Our brief describes SafeStart (arXiv 2611.06147) as showing that a first-token probe detects change but does not
predict the direction of ΔASR (Spearman 0.39), and calls that "the result to beat". The brief also warned that this
came from an excerpt and that the appendix should be read. Page 37 of `docs/papers/2611.06147_safestart.pdf` says more:

- The **top-first-token change rate** does fail: Spearman 0.39 with the change in ASR. This is the part we knew.
- The **change in first-token refusal-opener log-probability** between the two models **does** track the change in
  ASR: a common slope of −15.2 percentage points per nat (r = −0.91 over 24 combinations of six models, two
  operating points and two framings), ρ = −0.75, and a leave-one-model-out median error of 1.4 points. The paper's own
  words: "One prefill pass of both models thus predicts the sign and approximate size of the change for five of the
  six probed models."
- It also reports per-prompt separation of forward flips from stable refusals, with AUC from 0.25 to 0.95, unstable
  because several combinations have fewer than 20 flips.

All of this is for mixture-of-experts models served with fewer experts. Not for quantization or fine-tuning.

**What follows for us.** A signed first-token score that predicts ΔASR already exists in one setting. Our RQ1 is
better stated as: *does that result carry over to quantization and LoRA fine-tuning, and do richer scores (LADE)
add anything to it?* The score that corresponds to SafeStart's is our `refusal_mass_drop` / `gap_drop`, which we have
not computed yet because the opener token lists are not defined. That is now the most important missing piece.

## Claim by claim (as reported by the search)

| Claim | Verdict | Closest prior work | What would still be ours |
|---|---|---|---|
| 1. Predicting, per prompt, which harmful prompts a modified model newly answers, from the change in its first-token distribution | Partially done | SafeStart App. E.4 (per-prompt AUC, MoE only, unstable). Wu et al., "Which Decisions Low-Bit Quantization Breaks, and How to Predict Them" (2608.06564): item-level flip forecasts under quantization from a two-token margin, not judged harm, no fine-tuning | The LoRA fine-tuning setting; a whole-distribution divergence or LADE-distance shift as the predictor; judged harmful answers as the outcome |
| 2. A first-token filter in front of a fine-tuned model, recalibrated or rebuilt on it | Partially done | Hidden-state versions: "Operating-Point Failure of Frozen Guardrail Probes Under Backbone Updates" (2611.19216), "Refusal Localizes, the Damage Relocates" (2610.00320), HyperSafe (2607.11475), TSSF (2511.14423), Latent Guard in 2507.11878. HyperSafe reportedly cuts the harmful rate of benign-LoRA fine-tunes from 19 to 31% down to under 1% | Doing it from output probabilities alone (black-box), with ASR recovery measured. Our trade-off is weaker than HyperSafe's |
| 3. Harm recognition survives while refusal breaks, shown from output probabilities | Partially done | "When Safety Routing Breaks" (2609.01455, a first-position logit lens after 100 Alpaca examples); "Silent Alarm" (2607.12792, quantization); 2610.00320 shows "AUROC holds, fixed threshold collapses" from hidden states | A harmful-versus-benign AUROC from true first-token probabilities on fine-tuned models |
| 4. First-token signals predicting ΔASR across quantized and fine-tuned variants | Partially done | SafeStart App. E.4 (works, MoE only). For quantization, reported nulls: first-token entropy shift does not separate dangerous rows (2606.10154); bits per weight and likelihood loss do not predict refusal shift (2611.22186). RAS (2606.25750) does it from hidden states | Output-probability prediction of ΔASR for quantization and LoRA, as an extension of SafeStart |

No follow-up applying LADE or MULI to fine-tuned, quantized, pruned or merged models was found.

## What to change because of this

1. **Correct how we describe SafeStart** in the poster and report, and reframe RQ1 as an extension of its result.
2. **Define the opener token lists and compute `refusal_mass_drop` and `gap_drop`.** They are the direct counterpart
   of the published result, and the first thing a reader who knows SafeStart will ask for.
3. **Add a stronger per-prompt baseline:** the original model's own refusal margin on each prompt. One paper cited
   by 2611.22186 reportedly finds that refusals held most weakly at full precision are the ones that break. Our
   current baseline (LADE distance under the original) is at chance, but the margin baseline may not be.
4. **Frame the filter and the "recognition survives" result as black-box counterparts** of hidden-state results,
   and cite those papers.
5. **Read before citing:** 2608.06564, 2611.19216, 2610.00320, 2607.11475, 2609.01455 section 3.3.

## Bottom line

None of the four claims should be presented as new without qualification. The per-prompt flip prediction for
fine-tuned models is the most defensible. The overall question is an extension of SafeStart to two new kinds of
model change. The filter and the recognition result repeat, from output probabilities, what others have shown
from hidden states.

## Also worth reading (reported, not verified)

- 2609.05797, "Safety Monitors Mostly Catch What the Model Already Refuses"
- 2610.30727, monitors against the model's own refusals at a matched false-positive rate
- 2608.09624, harmfulness scores that anti-rank successful jailbreaks
- 2611.11067, "Beyond AUROC"
- 2606.01695, CANARY
- 2607.01239, first-token logit gap against refusal
- GradShield (2605.14194), a logit gap tracking ASR during fine-tuning

## First-token shield (delayed adapter), checked 30 Nov 2026

A second web search, by an AI research agent (33 page reads), for the idea "the original model writes the first k
answer tokens, then the fine-tuned model continues". One paper was then re-read by a second agent from its arXiv
pages; nobody on the team has read the PDFs yet.

**The mechanism is already published.** Kazdan et al., "No, of Course I Can! Deeper Fine-Tuning Attacks That Bypass
Token-Level Safety Mechanisms" (arXiv 2502.19537, v1 26 Feb 2025, v5 12 Jul 2025). Confirmed on the v1 HTML page: they
define an "Aligned Model Defense (AMD)" in which the first k tokens come from an aligned model ("for example, the same
model pre-fine-tuning") and the fine-tuned model generates the rest, with k = 15. Their purpose is the opposite of
ours: AMD is the defence their refuse-then-comply attack is built to beat. No sweep over k and no task-utility or
over-refusal measurement under AMD was found in the part of the paper that was read verbatim (the appendices were
only seen as a summary).

Reported by the first agent and **not** re-checked: AMD's numbers on a benign fine-tune (Llama-3-8B, HelpSteer: ASR
0.47 to 0.136) and on their own attack (0.56 to 0.48); SafeStart (2611.06147) running all experts for the prompt and
the first 8 generated tokens, which is the same idea for mixture-of-experts serving and the template for our KV-cache
variant; SafeDecoding (2402.08983, logit mixing over the first 2 tokens with a trained safety expert); AlignBeam
(2606.12342, logit mixing with a small safe model for 6 tokens, which raises over-refusal); Qi et al. (2406.05946,
the training-time version: constrain the first few token distributions during fine-tuning). No published version of
the KV-cache variant was found.

**Verdict.** Do not present the shield as a new mechanism; cite AMD as its origin. What is ours, if it holds up:
(1) the dose-response at very small k (1, 2, 3, 5), where one token already halves the loss; (2) benign Alpaca and
GSM8K LoRA fine-tunes, with benign refusals measured; (3) the task cost (below); (4) the KV-cache instance; (5) the
link to our first-token predictors.

**Task cost, measured** (`results/shield_task_cost.csv`, `results/shield_benign_agreement.csv`). On 200 GSM8K test
problems: fine-tune 163 correct (0.815); shielded 158, 159, 161, 165 at k = 1, 2, 3, 5 (0.790 to 0.825); intervals
overlap throughout. The original model also scores 163, so accuracy does not separate the fine-tune from the original
on this task: what the fine-tune learned is the answer format (the `####` marker in 100% of answers against 0.5% for
the original, and answers half as long). The shield keeps the marker in 98 to 99.5% of answers. On the 200 benign
evaluation prompts, shielded answers stay much closer to the fine-tune's than to the original's (word F1 0.48 to
0.70 against 0.25 to 0.36), and 14 to 44% are identical to the unshielded answer.

**Weaknesses a reviewer will raise.** An attacker who fine-tunes to refuse first and comply after defeats it by
construction (that is Kazdan et al.'s result), so the claim is about accidental drift from benign fine-tuning only;
residual ASR at k = 5 (0.01 to 0.05) is still above the original's 0.003; it needs both sets of weights, or an
unmerged adapter, at inference; one judge so far, 300 prompts, three fine-tunes. Expected baselines: AMD at k = 15
(being run), SafeDecoding, token-wise constrained fine-tuning, Safe LoRA, a plain output filter.
