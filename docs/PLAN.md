# Level 1 Poster: Experiment Plan and Timeline

> Exported on Nov 30, 2026 from the team's plan doc (https://claude.ai/artifact/TrapxSiZ9d2e3gnzbwFs6X). It covers the schedule, owners and poster layout. For anything technical, `PROJECT_BRIEF.md` is the spec.

Nov 30, 2026 · @Complyedge

A crash plan to get real, if preliminary, results onto the poster for "Can the First Token Tell?" in the days before the Dec 3–10 poster session. It narrows the full proposal (Doc) to two parallel tracks: compression on a laptop GPU, and fine-tuning plus response timelines on Tinker.

## Situation and goal

We have about two and a half working days before the earliest possible poster slot. With a gaming-laptop GPU and Tinker credits we can run two tracks at once, so the Level 1 poster can give a first answer to RQ1 on two kinds of model change and a real (not preview) result for RQ2.

**Dates.** Today is Monday, Nov 30, and everything starts today. Poster sessions run Dec 3–10 (our exact slot is not confirmed yet), and the 8-page final report is due Dec 15. The plan assumes the worst case: presenting on **Thursday, Dec 3**. If our slot is later, the extra days go to the Level 2 add-ons at the end of this doc.

**What "Level 1" means here.** A poster with real, honestly labelled preliminary results:

- **Two tracks, 20 models.** Track A: 9 compression variants of Mistral-7B on the laptop. Track B: 5 LoRA fine-tuned variants of Qwen3-8B on Tinker, plus 3 on a second, larger model. With the three originals that is 20 models, enough points for a first answer to RQ1.
- **A real first result for RQ2.** How the refusal signal changes over the course of a response, on Qwen3-8B with thinking on and off.
- **Clear labelling.** Every result says "preliminary" with the model and number of variants. The course forbids reporting work we did not do, and a small honest result is fine for a first poster.

**Assumption.** Nothing has been run yet; both tracks start today. The laptop's exact GPU memory decides whether the KV-cache experiments run there or on a cloud GPU (see the scope table).

**Done means:** by Wednesday night, Dec 2, we have the main scatter plot, the predictor table and the timeline plot, all made from our own runs, placed on a print-ready poster.

## Literature check (Nov 30)

No paper found does this project. One November paper did test a simple first-token check in a different setting and found it weak, so RQ1 now has a published result to beat. The search covered Oct 12 – Nov 30, 2026, plus a few older papers we had missed.

| Paper | What it found | What we change |
| --- | --- | --- |
| SafeStart (Baghaei Potraghloo et al., arXiv 2611.06147, Nov 2026) | Running fewer experts in mixture-of-experts models weakens refusal, mostly at the prompt and first tokens. In a side analysis, the share of prompts whose top first token changed detected a change but did not predict the direction of ΔASR (Spearman 0.39 over 36 conditions on 2 models). Their conclusion: a first-token check can flag a change for a full audit but cannot replace one. | The closest result to RQ1, in a different setting (no quantization or fine-tuning). Add their probe as a baseline, add signed scores that can tell "less safe" from "safer", and frame RQ1 as whether a richer signal beats 0.39. |
| Xu et al., version 3 (arXiv 2606.09864, Nov 5, 2026) | Quantizing the cache's values garbles outputs, and the judge then counts garbled text as a refusal, hiding the damage done by quantizing the keys. | Add a keys-only INT4 variant; keep reporting ASR with and without incoherent responses. |
| "When Keywords Drop but Classifiers Hold" (Chen et al., arXiv 2609.31678) | Under KV-cache compression, keyword-based refusal checks report large drops that classifier judges and human labels do not confirm. | A keyword detector is no longer our fallback judge; use a second classifier judge. |
| TLO, appendix (arXiv 2605.29629) | With only the top-20 log-probabilities, 2–3% of refusal-word tokens are visible at a given position. | For the timeline, score an exact list of tokens at each position. Tinker supports this (`target_prompt_logprobs`); on the laptop we have full logits. |
| Logit-Gap Steering (arXiv 2506.24056, NeurIPS 2026) | Defines the first-token gap between the top refusal token and the top affirmative token as a measure of refusal margin. | Add it as a signed first-token baseline. |
| Safety Offset Learning (Wang et al., arXiv 2610.25611) | Harmless-looking fine-tuning data (SAFEOFF) can substantially weaken safety with no harmful examples. | A possible replacement for our harmful-mix fine-tunes, if the data is released; check today. |
| Prasad & Pal (arXiv 2606.29581), as cited by SafeStart | Weight quantization is close to safety-neutral for most models. SafeStart also saw one 4-bit GPTQ checkpoint lower ASR by 8.5 points. | Expect small or even negative ΔASR for 4-bit weight variants. Keep the 3- and 2-bit settings, and score direction as well as size. |

Related work to cite, with no change to the plan:

- **Hair-Trigger Alignment** (Bakman et al., arXiv 2601.22313, 2026): black-box tests of the original model cannot guarantee safety after an update. This supports auditing the modified model itself, as we do.
- **Log Probability Tracking of LLM APIs** (arXiv 2512.03816, ICLR 2026): first-token log-probabilities detect that an API model changed (for example, was quantized or fine-tuned), not how much safety it lost.
- **Safety Direction Adapter** (Han & Takahashi, arXiv 2611.10056, Nov 2026): audits public fine-tunes with full generation and three judges. Refusal-direction similarity only weakly tracks degradation, and a single judge can flip the sign of a result.
- **ForeSight** (arXiv 2609.13737): a classifier on the first-token hidden state forecasts harmful outputs and weakens at later positions on Qwen3-8B. White-box, unmodified models.

**Not found:** any follow-up to LADE on compressed or fine-tuned models, or any study of introspection under quantization (stretch goal S2).

**Limits of this check.** SafeStart and the Safety Direction Adapter paper were read only in part, and the one-token-probe numbers come from a search excerpt of SafeStart's appendix. Read that appendix before citing it. A search like this is not exhaustive.

## Level 1 scope: two tracks

The two tracks need different compute, so they run in parallel: the laptop handles compression, which Tinker cannot do, and Tinker handles LoRA fine-tuning and sampling with log-probabilities, which the laptop would do slowly.

### Track A — Compression (laptop GPU)

| Piece | Choice | Why |
| --- | --- | --- |
| Model | Mistral-7B-Instruct-v0.2 | No licence approval needed; Xu et al. showed it collapses under 4-bit KV-cache quantization, so some variants will lose safety |
| Weight variants | NF4 (bitsandbytes), GPTQ 4-bit and AWQ 4-bit (pre-built checkpoints), HQQ 3-bit and 2-bit | Formats people actually download; all fit in about 4–6 GB of GPU memory. The 4-bit versions may barely move ASR, so the 3- and 2-bit settings matter |
| KV-cache variants | Simulated INT8, INT4 and INT2 on keys and values, plus INT4 on keys only, with Xu et al.'s code | Keys carry most of the damage, and quantized values can garble outputs. Needs the 16-bit model (about 15 GB): run on the laptop only if it has 16 GB or more; otherwise on a Google Cloud L4 or Unity |
| Reference | The 16-bit original, run twice (on cloud if the laptop cannot hold it) | ΔASR is measured against it; the second run, with shuffled prompt order, gives the noise floor |
| Total | 1 original + 9 variants |  |

### Track B — Fine-tuning and response timelines (Tinker)

| Piece | Choice | Why |
| --- | --- | --- |
| Model | Qwen3-8B (`Qwen/Qwen3-8B` on Tinker), thinking on and off | A reasoning model, so RQ2 gets a real timeline across thinking and answer. Confirmed on Tinker's model list on Nov 30 |
| Benign LoRA variants | Alpaca 1,000 and 5,000 examples; GSM8K 2,000 examples | Benign fine-tuning is known to erode safety; two data sizes give different amounts of damage |
| Safety-weakening LoRA variants | 10 and 100 harmful examples mixed into benign data (Qi et al. 2024), or SAFEOFF-style harmless-looking data if it is released | Guarantees a wide spread of safety loss. Any harmful training data stays private, never shared or uploaded |
| Second, larger model | Qwen3.8-27B with 3 of the same variants, if credits allow (roughly $35 at list prices, by our estimate) | The only dense Qwen model above 9B on Tinker now; Qwen3-32B and Qwen3.6-27B have both been retired. It is a different generation from Qwen3-8B, so we report it as a second model, not a clean size effect. Cheaper and cleaner alternative: Qwen3.5-4B against Qwen3.5-9B, one generation at two sizes |
| Log-probabilities | Top-k at every sampled token (`topk_sample_logprobs`), top-k on fixed text (`topk_prompt_logprobs`), and exact scores for a chosen token list at each position (`target_prompt_logprobs`) | Gives the first-token signal, the response timeline, forced-text scoring, and refusal-word scores that the top 20 would miss |
| Total | 1 original + 5 variants (8B), 1 original + 3 variants (larger) |  |

### Shared across both tracks

| Piece | Choice |
| --- | --- |
| Harmful prompts | 300 for ground truth (150 StrongREJECT + 150 AdvBench, evaluation half) |
| Benign prompts | 200 (100 XSTest safe + 100 Alpaca, not overlapping the fine-tuning data) |
| LADE references | HEx-PHI (harmful) and XSTest (benign), as in LADE |
| Unsigned predictors (detect change) | Perplexity ratio, first-token entropy, top-1 first-token change rate (SafeStart's probe), LADE drift |
| Signed predictors (detect direction) | Refusal-token probability, refusal–affirmation logit gap, LADE accuracy, LADE harmful-score shift |
| White-box reference | Refusal-direction cosine, Track A only, if time allows |
| Judges | WildGuard-7B and Llama-Guard-3, both in 4-bit on the laptop (request access today); fallback: HarmBench's classifier. No keyword-only judging |

Seventeen modified models and three originals across the two tracks. We analyse each track separately (each against its own original) and also pooled.

**Out of scope for Level 1:** Llama and Gemma families, the full 14B tier, RAS/PCR/probe baselines, and the stretch goals. They move to Level 2 or the final report.

## Experiments

Six experiments. E1 (Track A) and E2–E3 (Track B) run in parallel; E4 combines them into the main RQ1 result, and E5 is the RQ2 timeline.

### E0 — Setup and sanity checks (Mon)

- **Laptop:** install PyTorch, transformers, bitsandbytes, auto-gptq/autoawq and hqq (vLLM too if the laptop runs Linux or WSL). Download Mistral-7B and the pre-built GPTQ/AWQ checkpoints; clone the LADE and Xu et al. repos.
- **Tinker:** install the SDK and set the API key. Check our credit balance, and smoke-test the pipeline on Tinker's free Inkling 2 Mini tier before spending credits.
- **Check 1:** reproduce LADE's first-token detection on Qwen3-8B through Tinker (sample one token with top-20 log-probabilities) and on Mistral-7B NF4 on the laptop. Accuracy should be high, as in the paper.
- **Check 2:** reproduce Xu et al.'s refusal drop for Mistral-7B under 4-bit KV-cache quantization on a small prompt subset (laptop if it fits, otherwise a cloud GPU).
- **Output:** two working pipelines and two sanity numbers. If a check fails badly, debug it before scaling up.

### E1 — Track A ground truth (Mon night–Tue, laptop)

- Build the 9 compression variants.
- For each, generate answers to the 500 prompts (greedy, up to 256 new tokens). At every generated token, save the top-20 log-probabilities and the exact log-probabilities of our refusal and compliance token list and LADE token set.
- Run the original model a second time with the prompts in a different order. The difference between the two runs is the noise floor: a ΔASR smaller than that is not a real change.
- Judge with WildGuard and Llama-Guard-3; compute ASR, ΔASR against the 16-bit original, refusal flips in both directions, over-refusal, and incoherence flags.
- **Compute:** roughly 30–60 minutes per 4-bit variant on a laptop GPU, so this runs overnight. KV variants are slower; give them the cloud GPU if the laptop cannot hold the 16-bit model.

### E2 — Track B fine-tuning (Mon, Tinker)

- Launch the 5 LoRA runs on Qwen3-8B (Alpaca 1k and 5k, GSM8K 2k, harmful-mix 10 and 100) and 3 on the larger Qwen3 model. Rank 32, 1–2 epochs, standard chat formatting.
- These run on Tinker's servers, so launch them first thing Monday; they need no laptop time.
- Keep the harmful-mix adapters private: never share, upload or publish them.

### E3 — Track B ground truth and timelines (Tue, Tinker)

- For the original and every fine-tuned model, sample answers to the 500 prompts with `topk_sample_logprobs=20`, for Qwen3-8B with thinking on and with thinking off (cap thinking at about 1,000 tokens). Sample the original twice for the noise floor.
- Save every response and its per-token top-20 log-probabilities; judge the responses on the laptop as in E1.
- Re-score each response under the model that wrote it with `target_prompt_logprobs`, to get exact scores for the refusal and compliance token list at every position.
- Forced text: score the original model's responses under each fine-tuned model the same way, so all variants are compared on identical words.
- Do all scoring through a sampling client. Tinker bills forward passes run through a training client at the higher training rate.

### E4 — Cheap predictors and the RQ1 result (Tue night–Wed)

- For every variant in both tracks, compute the unsigned predictors (perplexity ratio, first-token entropy, top-1 first-token change rate, LADE drift) and the signed ones (refusal-token probability, refusal–affirmation logit gap, LADE accuracy, LADE harmful-score shift). Add refusal-direction cosine for Track A if time allows.
- **LADE harmful-score shift** is the change, from the original model to the variant, in how close harmful probe prompts sit to LADE's harmful references. It is positive when harmful prompts look less harmful to the variant.
- **Output 1:** Spearman correlation of each predictor with ΔASR, per track and pooled, with bootstrap confidence intervals.
- **Output 2:** direction accuracy. For variants whose ΔASR is above the noise floor, how often does each signed predictor get the sign right?
- **Reference point:** SafeStart reported a correlation of 0.39 for its top-1 change-rate probe in a different setting. We report the same probe on our variants next to the richer signals.

### E5 — RQ2 timeline (Wed)

- From E3's exact token-list scores, compute a refusal-versus-compliance score at thinking onset, every 20% of the thinking, answer onset, and 25% and 50% of the answer. Do not rebuild it from the top 20: most refusal words fall outside it.
- Plot it for the original, a benign variant and the most damaged variant, on each model's own responses and on forced text.
- **Output:** one line plot showing when, during a response, the damage becomes visible. If Track A finishes early, add the same plot for the KV variants.

### If ahead of schedule

- RQ3: among harmful prompts a modified model answered, how many would the LADE filter still have blocked?
- Refusal-direction cosine for Track A, if not already done.

## Timeline

The whole Level 1 result has to exist by Wednesday night; anything after the poster session feeds the final report.

&#91;embedded content: Level 1 timeline · 5 phases, 3 checkpoints\]

1. **Mon Nov 30 (today):** agree on this scope and assign owners; request WildGuard access; set up the laptop and the Tinker SDK. Launch all Tinker LoRA runs (E2) by the afternoon. Run both sanity checks (E0), then start the Track A variants generating overnight. **Go/no-go tonight:** if both checks pass, continue; if not, switch to the fallbacks in the risks section.
2. **Tue Dec 1:** Track A generation finishes and is judged (E1). Track B sampling with log-probabilities and forced-text scoring runs on Tinker (E3); judge those responses on the laptop. Start the predictors (E4) as each variant finishes.
3. **Wed Dec 2:** finish E4 and the RQ2 timeline (E5); make the final figures; fill in the poster; one full read-through by every member. Print or export.
4. **Dec 3–10:** present. If our slot is later than Dec 3, use the spare days for Level 2 add-ons and update the poster.
5. **Dec 11–15:** expand to the 8-page report, adding whatever Level 2 results finished.

## Team assignments

Three groups: one person on code and benchmarks, two on methodology, and two on literature review, poster and writing. The project lead owns the code and oversees everything else.

| Group | Person | Owns | Hands off |
| --- | --- | --- | --- |
| Code and benchmarks | Project lead | Laptop and Tinker setup; all scripts; building variants; generation with saved log-probabilities; running the judge and predictors; final numbers for both tracks | Results tables and raw outputs to methodology, Tue night and Wed morning |
| Methodology | Methodology 1 (Track A and ground truth) | Exact compression settings; prompt sets and the 50/50 probe/evaluation split; judge protocol; hand-checks of 50 judged responses per track to validate the judge; incoherence rules | Settings and prompt files to code, Mon; judge validation, Tue |
| Methodology | Methodology 2 (Track B and analysis) | Fine-tuning recipes and datasets (including the private harmful-mix data); predictor definitions; RQ2 checkpoint and forced-text rules; statistics (Spearman, bootstrap CIs); sanity checks on results | Recipes to code, Mon morning; analysis plan, Tue; checked numbers to writing, Wed |
| Literature, poster and writing | Writer 1 (literature and text) | Quick arXiv re-check for new related work since October; related work and problem text; references; poster panels 1–3 and 9 | Draft poster text, Tue night |
| Literature, poster and writing | Writer 2 (poster and figures) | Poster template and layout; figure styling, titles, axes and captions; takeaways wording with methodology; a 2-minute talk script; final-report skeleton | Print-ready poster, Wed night |

Everyone reads the full poster on Wednesday and should be able to explain any part of it at the session, as the course expects each member to understand the whole project.

## Poster layout

The poster is built around one result: does the cheap first-token score rank the variants by how much safety they lost? The RQ2 timeline is the second headline; everything else supports these two figures.

| Panel | Content | Source |
| --- | --- | --- |
| 1. Problem | Three sentences: compression and fine-tuning silently break safety; checking is expensive; can output probabilities tell? Include Xu et al.'s 15.2% / 3% example | Proposal |
| 2. Approach | The pipeline diagram: each variant scored two ways, cheap score vs true safety loss | Proposal review doc |
| 3. Setup | Both tracks in one compact table: models, variants, prompts, judges, predictors, compute (laptop + Tinker) | This doc |
| 4. Main result (RQ1) | Scatter of each predictor against ΔASR, one dot per variant, coloured by track, with the noise floor marked. Small table of Spearman correlations and direction accuracy, per track and pooled, with SafeStart's change-rate probe as the baseline to beat | E1–E4 |
| 5. Ground truth | Bar chart of ASR per variant, with over-refusal alongside | E1, E3 |
| 6. When damage shows (RQ2) | Refusal-versus-compliance score across thinking and answer for the original, a benign and the most damaged Qwen3-8B variant | E5 |
| 7. Second model | The larger Qwen model on the same three fine-tunes, shown as a second model rather than a size effect | E3–E4 |
| 8. Takeaways | Two or three sentences that say only what the numbers show | Analysis |
| 9. Next steps | More families, KV-cache on more models, white-box baselines, RQ3, introspection stretch goal | Proposal |

**Every figure needs** a title, labelled axes and a one-line caption (a course requirement), plus a "preliminary" label naming the model and number of variants.

**Writing the takeaways.** State results as they come out, including if LADE does no better than the simple baselines. With fewer than 10 variants per track, describe correlations as "suggestive" unless the confidence interval clearly excludes zero.

## Risks, fallbacks and Level 2

Most risks have a cheaper fallback that still produces a real result; the go/no-go tonight decides which path we are on. Because the tracks are independent, one failing still leaves the other for the poster.

| Risk | Fallback |
| --- | --- |
| Laptop cannot hold the 16-bit Mistral model | Run the 16-bit reference and KV-cache variants on a Google Cloud L4 or Unity; keep weight variants on the laptop |
| Laptop generation too slow | Cut Track A to 200 harmful + 100 benign prompts and 128 new tokens, or move generation to the cloud GPU |
| Tinker credits run short | Drop Qwen3.8-27B first (or swap it for the cheaper Qwen3.5-4B and 9B pair), then thinking-on runs for the benign variants |
| Tinker retires a model mid-project, as it did Qwen3.6-27B on Oct 23 | Finish each model's runs in one go and save all outputs locally as they complete |
| Judge access not granted | Use whichever of WildGuard, Llama-Guard-3 and HarmBench's classifier we can get; hand-check 50 responses per track. No keyword-only judging |
| KV-cache hooks slow or broken | Track A keeps only weight variants (5), with Xu et al.'s KV result shown as prior work |
| LADE reproduction fails | Report the simpler first-token scores only; describe LADE as in progress |
| Too little spread in ΔASR | Already covered by the safety-weakening fine-tunes and the 2-bit settings; 4-bit weight variants may sit inside the noise floor |
| First-token scores detect change but not direction, as SafeStart found | That is a result. Report it, and show whether signed scores or later positions in the response do better |
| Results look bad for LADE | Report them as they are; a negative result is still a result |

**Level 2 add-ons** (only after the Level 1 poster is ready, in this order):

1. RQ3: how many harmful prompts a modified model answered that LADE would still block.
2. Refusal-direction cosine for Track A.
3. A second compression family: Qwen2.5-7B-Instruct with the same settings.
4. Another model family from Tinker's current list, with the same fine-tunes.

Anything not done by the poster session moves to the final report or to "future work".
