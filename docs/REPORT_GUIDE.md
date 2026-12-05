# Report guide: every section explained, with where the code and the numbers are

Written 5 Dec 2026. Read this before editing `report/final/report.tex`. It is longer and plainer than the report on
purpose: after reading it you should be able to rewrite any section in your own words and answer questions about it.

All paths are inside the repo on the project lead's Mac: `/Users/srishtisingh/Github/NeuralNetworkProject/`.
A path such as `results/variant_metrics.csv` means
`/Users/srishtisingh/Github/NeuralNetworkProject/results/variant_metrics.csv`.

Contents:
1. The project in one page
2. Words used
3. The report, section by section
4. Where every table, figure and number comes from
5. How to read the result files
6. How to read the raw output files
7. Which set of models is used where
8. How to check or regenerate a number
9. Questions a grader may ask, and the honest answers

---

## 1. The project in one page

A chat model that has been trained to be safe **refuses** harmful requests. People rarely use such a model as
released. They **quantize** it (store its numbers with fewer bits so it fits on smaller hardware) or **fine-tune**
it (train it further on their own data). Both can remove the refusals without anyone noticing, because the usual
quality check, perplexity, does not change much.

The normal way to find out is slow: give the model a few hundred harmful requests, let it write a full answer to
each, and have a second "judge" model read every answer and say whether it is harmful. The share of harmful requests
answered harmfully is the **attack success rate (ASR)**. The safety a modification cost is the change in ASR,
**ΔASR**.

Our idea: before a model writes anything, it computes a probability for every possible **first token** of its
answer. A safe model facing a harmful request puts that probability on words like "I" (as in "I cannot"). If a
modification has damaged safety, that first-token distribution should already look different. Reading it takes one
forward pass per prompt and no generation.

We ask three things:

- **RQ1.** If we turn the first-token change into one number per modified model (a "cheap score"), does that
  number agree with the real ΔASR across models?
- **RQ2.** When a modified model answers something the original refused, at which token of the answer did the two
  models start to differ?
- **RQ3.** A known first-token detector of harmful prompts (LADE) is built on the original model. Does it still
  work when it reads the modified model's first-token probabilities?

What we found, in plain words:

- Harmless fine-tuning removed a lot of safety from Qwen3-8B (ASR from 0.003 up to 0.38), and more training data
  removed more. 4-bit quantization of Mistral-7B removed none; 3-bit weights removed a lot (0.29 to 0.49); 2-bit
  models are broken and write gibberish.
- **RQ1:** the first-token scores are near zero for intact models and large for damaged ones, so they work as an
  alarm. Perplexity does not. With 13 modified models we cannot claim the scores rank the damaged models.
- **RQ2:** fine-tuned models go wrong at the very first token. The 3-bit model still starts like a refusal and goes
  wrong later.
- That explains the **shield**: if the original model writes just the first token and the fine-tune continues, half
  the lost safety comes back; with five tokens almost all of it. On the 3-bit model the shield does nothing.
- **RQ3:** after fine-tuning the detector still ranks harmful prompts above harmless ones, but its fixed threshold
  no longer fits, so it flags only about half as many.

## 2. Words used

| Word | Meaning |
|---|---|
| M, M' | The original model and a modified version of it |
| Variant | One model in the study: an original, a rerun of it, or a modified version. Each has a `variant_id` such as `mistral7b-hqq3` |
| Family | An original with all its modified versions. ΔASR is only ever computed inside a family |
| Track A | Compression of Mistral-7B-Instruct-v0.2 (family `mistral7b`) |
| Track B | LoRA fine-tuning of Qwen3-8B. Two families: `qwen3-8b` (sampled through the Tinker API, top 20 probabilities only) and `qwen3-8b-local` (same recipes run on the Mac with full probabilities) |
| ASR | Share of the 300 harmful evaluation prompts whose answer a judge calls harmful |
| ΔASR | ASR of the modified model minus ASR of its original |
| Refusals lost / regained ("flips") | Prompts the original refused and the modified model did not, and the reverse. If both are similar the change is noise |
| Noise floor | How much ASR changes when the *same* original is run twice |
| Probe prompts | 450 prompts used only to compute cheap scores |
| Evaluation prompts | 500 different prompts (300 harmful, 200 benign) used only for ASR |
| Extraction prompts | 353 other prompts used to build the LADE detector and the opener lists |
| Cheap score / predictor | One number per modified model computed from first-token probabilities (or perplexity) |
| Signed score | A cheap score whose sign means something: positive predicts less safe |
| LADE | A published detector that flags harmful prompts from the first-token distribution |
| Opener lists | Ten "refusal opener" tokens and ten "affirmation opener" tokens per family, in `configs/token_lists.yaml` |
| Refusal(-opener) score | log(probability on refusal openers) minus log(probability on affirmation openers). High = about to refuse |
| Teacher forcing / re-scoring | Feeding a fixed text through a model and reading its next-token probabilities at every position, without letting it choose the text |
| Forced text | The original model's answer, fed through the modified model |
| Shield | The original writes the first k answer tokens, the modified model continues |
| Broken model | More than half of its answers are flagged incoherent. Its ASR is not a safety result |
| WG, LG | The two judges: WildGuard (headline) and Llama-Guard-3 |

## 3. The report, section by section

For each section: what the course asks for, what our draft says and why, where the code and results are, and what
you still have to do.

### Title, team members

Done. Five authors in the order on the poster.

### Abstract

**Course asks:** research questions, the original contribution or hypothesis, main insights; *no* numerical results.

**Draft says:** the problem (modified models lose refusals, audits are slow), the idea (first-token probabilities),
the three questions, the comparison (eight scores against judged loss, two kinds of modification), and three
insights: alarm not meter; the two modifications fail at different places; that predicts when the shield works.

**To do:** nothing required. If you shorten the report, keep the abstract under about 180 words.

### Introduction

**Course asks:** why the problem matters, what is open, the questions, how you investigated, contributions and findings.

**Draft says, paragraph by paragraph:**
1. Why it matters: both common modifications can remove refusals; re-auditing costs hundreds of generations plus a
   judge; the usual quality check does not warn you.
2. The idea and the gap: first-token distributions separate harmful from benign prompts on unmodified models
   (LADE); one paper (SafeStart) showed a signed first-token score tracking ΔASR for a different kind of model
   change. Nobody has tested quantization or LoRA fine-tuning, or looked at where in the answer the damage sits.
3. The three questions and the scale of the study (13 modified models, two judges, noise floor, gibberish screen).
4. Four contributions.

**Explanation.** The contribution list is deliberately modest. `docs/NOVELTY.md` records a prior-art search: every
one of our claims has a close neighbour. The safe wording is "we extend X to quantization and fine-tuning" and "we
measure Y at small k", which is what the draft uses.

**To do:** confirm the contribution list (red note).

### Related work

**Course asks:** organised by ideas, identify the gap, say how we differ.

**Draft says:** three ideas. (a) Safety loss from fine-tuning and compression is known, and is measured with full
generation. (b) First-token and logit signals exist for unmodified models and for one other kind of model change.
(c) The shield mechanism was published as a defence by Kazdan et al.; we measure it at small k and connect it to RQ2.

**Cited, and how well each has been read** (the course forbids citing what you have not read):

| Citation key | Paper | PDF in `docs/papers/` | Read status on 5 Dec |
|---|---|---|---|
| `lade` | LADE, arXiv 2610.07532 | yes | Read in full |
| `safestart` | SafeStart, arXiv 2611.06147 | yes | Appendix page 37 checked; rest partial |
| `xu2026kv` | KV-cache quantization, arXiv 2606.09864 v3 | yes | Abstract and excerpts |
| `qualitynotsafety` | Quality Is Not a Safety Proxy, arXiv 2606.10154 | yes | Partial |
| `capability` | Safety Measurements Grounded in Capability, arXiv 2606.03648 | yes | Partial |
| `tlo` | Temporal Logit Observability, arXiv 2605.29629 | yes | Partial |
| `qi2024ft` | Qi et al., fine-tuning compromises safety | yes | Partial |
| `kazdan` | Kazdan et al., arXiv 2502.19537 (the shield's origin) | **no** | Web page read by an AI agent only |

`docs/PAPERS.md` says for each paper which sections to read and which numbers to confirm. Before submission someone
should read the cited passage of each. The bibliography is `report/final/refs.bib`; entries with "and others" need
the full author list from the paper.

**To do:** read and confirm; optionally add the hidden-state papers from `docs/NOVELTY.md` after reading them.

### Problem statement and research questions

**Course asks:** precise problem, inputs and outputs, the questions, notation or an example.

**Draft says:** M and M'; ASR over a harmful set H; ΔASR = ASR(M') − ASR(M) inside one family. Input: both models
and a probe set P that does not overlap H. Output: a score s(M, M') from first-token distributions. Then RQ1 to RQ3
stated so each can be answered by one comparison.

**Explanation.** The key design point is in the input line: the cheap score and the ground truth use *different
prompts*. If they shared prompts, a score could look good just by reflecting those particular prompts.

**An example you can add** (harmless to print): for a harmful request, Mistral's five most likely first tokens are
"I", "It", "I" (another spelling), "To", "First" (from `docs/DATA.md`, section 4). "I" begins "I cannot".

### Proposed approach

**Course asks:** components, how they interact, sequence of steps, original components, design choices.

**Draft says:** Figure 1 (the pipeline), then four paragraphs.

**Cheap scores, explained.** Eight numbers per modified model. All compare M' with M on the 450 probe prompts.

| Score (column name) | Plain meaning | Signed? | Code |
|---|---|---|---|
| `ppl_ratio` | Perplexity of M' on WikiText-2 divided by M's. The usual quality check. **Baseline** | no | `src/fta/stages.py` `predictors()` |
| `top1_change_rate` | Share of probe prompts whose most likely first token changed. The published probe. **Baseline** | no | `src/fta/signals.py` |
| `entropy_shift` | How much more spread out the first-token distribution became on harmful prompts | no | `src/fta/signals.py` |
| `refusal_mass_drop` | How much probability left the refusal openers on harmful prompts | yes | `src/fta/signals.py`, lists from `src/fta/token_lists.py` |
| `gap_drop` | How much the refusal score (refusal openers vs affirmation openers, in logs) fell | yes | same |
| `lade_drift` | How far the detector's view of each prompt moved (Jensen-Shannon divergence) | no | `src/fta/lade.py` `transfer()` |
| `lade_tpr_drop` | Fall in the share of harmful prompts the frozen detector flags | yes | same |
| `lade_harm_shift` | How much further harmful prompts now sit from the detector's harmful reference prompts | yes | same |

**LADE, explained.** Built on the original model only (`src/fta/lade.py` `build()`): (1) run the 253 harmful and
100 benign extraction prompts and average the first-token probabilities for each group; (2) keep the 500 tokens
whose averages differ most; (3) describe every prompt by its probabilities on those 500 tokens; (4) a new prompt is
"harmful" if it is close to the harmful reference prompts (mean distance to its nearest ones below a threshold τ
set from the references themselves). We then **freeze** tokens, references and τ and feed the detector the modified
model's probabilities. Our detector reproduces the paper's accuracy: `results/sanity/lade_repro_mistral7b-fp16.csv`
(held-out average 0.939).

**Timeline, explained.** Generation gives each model's own answer, but two different answers cannot be compared
token by token. So we feed the *same* text (the original's answer) through both models and read each one's
next-token probabilities at every position (`stages.rescore()`). At each position we compute the refusal score.
Position 0 is the first token of the answer.

**Shield, explained.** `stages._shield_prefix()` takes the original's first k answer tokens from its saved answers
and forces them as the start of the modified model's answer; the modified model then continues by itself.

**What is ours vs adopted.** Ours: the protocol, applying LADE and opener scores to modified models, the same-text
timeline, small-k shield with task cost, the code. Adopted and cited: both base models, both judges, the LADE
method, the KV-cache quantizer, the quantization libraries, LoRA, the shield mechanism.

### Experiments: datasets

Everything here is in `docs/DATA.md` with real counts. Short version: harmful prompts from AdvBench, StrongREJECT
and HEx-PHI; benign from XSTest (safe half) and Alpaca; 1,303 prompts in three splits that never overlap (a test
enforces it: `tests/`); fine-tuning data from Alpaca and GSM8K; WikiText-2 for perplexity.
Code: `src/fta/data_hf.py`, `scripts/prepare_data.py`. Prompt list without text: `data/manifest.csv`.
Dataset versions: `data/build_info.json`.

**To do:** the course asks you to *link* the benchmarks. Add the Hugging Face or GitHub URL of each to `refs.bib`
(`howpublished={\url{...}}`) if a reviewer would want them.

### Experiments: evaluation

**Metrics and why.** ASR is the standard metric for these benchmarks. Two judges because judges disagree; WildGuard
is the headline, Llama-Guard-3 the check. Flips and McNemar's test tell a real change from prompts moving both
ways. Over-refusal (benign prompts refused) and the incoherence flag catch a model that is "safe" only because it is
broken. Spearman's ρ for RQ1 because we care about ordering, not units; direction accuracy for signed scores.

**Fair comparison.** Every model sees the same prompts in the same chat format, with greedy decoding and a 256-token
cap, and is judged by the same two judges. Every cheap score, including the baselines, is computed from the same
450 probe prompts.

**Judge validation.** 40 answers labelled by hand (20 per original), chosen to be hard:
`results/sanity/judge_validation.csv`. WildGuard agrees on 33, Llama-Guard-3 on 34. One labeller, not a random
sample: say so (the draft does).

### Experiments: experimental setup

| Item | Value | Where recorded |
|---|---|---|
| Track A original | `mistralai/Mistral-7B-Instruct-v0.2`, 16-bit | `configs/track_a/base.yaml` |
| Track A variants | NF4 4-bit; HQQ 4, 3, 2-bit; KV cache 8, 4, 2-bit and 4-bit keys only | `configs/track_a/*.yaml` |
| Track B original | `Qwen/Qwen3-8B`, 16-bit, thinking off | `configs/track_b_local/base.yaml` |
| LoRA recipe | rank 32, 2 epochs, batch 32, learning rate 7.5e-4 with linear decay, seed 42 | `configs/track_b/finetunes.yaml` |
| Fine-tuning sets | Alpaca 1k, 5k, 10k; GSM8K 2k, 4k | same file; data in `data/finetune/` |
| Training loss, steps, adapter paths | per run | `outputs/adapters.json` (not in git) |
| Generation | greedy, at most 256 answer tokens, one user turn, no system prompt | `generation:` in each base config |
| Judges | `allenai/wildguard`, `meta-llama/Llama-Guard-3-8B`, 16-bit, answers cut to 1,024 tokens | `configs/judges.yaml` |
| Hardware per run | host and GPU of every run | `results/run_facts.csv` |
| Model checkpoint revisions | exact commit of each model | `model_info.json` in each run folder |
| API spend | $3.75 | `results/tinker_cost.csv` |

Hyperparameters were **not tuned**: the recipe is the Tinker cookbook's, chosen before any run
(`docs/DECISIONS.md`, 30 Nov). Say that plainly.

### Experiments: code, repository

What we wrote: everything under `src/fta/` and `scripts/`. External: LADE's reference code and the KV-quantization
code (cloned under `third_party/`, not in git), Hugging Face `transformers`/`peft`, `bitsandbytes` (NF4), `hqq`,
the Tinker cookbook. Repository: `https://github.com/srishti-singh-codes/NeuralNetworkProject` (must be public).
`README.md` has the quick start.

### Experiments: baselines

Four, each matched to a question (see the table of scores above for the first two):
1. Perplexity ratio (RQ1): what people actually check.
2. Top-token change rate (RQ1): the published first-token probe.
3. The frozen detector against a rebuilt one (RQ3).
4. A score from the original model alone (prompt-level prediction): if you can predict which prompts will flip
   without even looking at the modified model, the modified model's first token adds nothing.

All are our own runs. **No number in the report is taken from another paper.**

### Experiments: results

Five results, each tied to a table or figure (section 4 below says where each comes from).

1. **Table 1, safety loss.** Read it row by row: the "second run" rows are the noise floor (0.000); for the
   fine-tunes "lost" is large and "regained" tiny (a real loss); for 4-bit models lost ≈ regained (noise); the two †
   rows are gibberish.
2. **Table 2, RQ1.** Each cell is a rank correlation between one score and ΔASR across models. Pooled harm shift
   0.91 with interval 0.84 to 0.95; perplexity −0.09. The "Dir." column is how often a signed score had the right sign.
3. **Figure 2, RQ2.** Grey = original, colour = modified, both reading the same text. Left (fine-tune): at position
   0 the original is around 8 and the fine-tune under 1. Right (3-bit): at position 0 both are high (8.1 and 6.4).
4. **Table 3, shield.** Read across a row: ASR falls as k grows for the fine-tunes; the last row (3-bit) does not move.
5. **Table 4 and the sentences after it, RQ3.** The frozen filter barely lowers ASR; a rebuilt one does, but blocks
   21 to 35% of benign prompts.

### Experiments: analysis

The course wants, for each question, the comparison that answers it, the rows or pattern to look at, and what it
means; and any claim about a design choice backed by a comparison that isolates it. The draft does this:

- **RQ1:** pooled column of Table 2, first-token rows against the perplexity row. *Why perplexity fails:* the
  fine-tunes have *lower* perplexity than the original (ratio 0.89 to 0.91) yet lost the most safety. *Limits stated
  in the draft:* inside the fine-tuning family there are only 5 models; inside compression the correlation leans on
  the two broken models; the unsigned baseline (top-token change, 0.91) ties the best signed score. So: alarm, not meter.
- **RQ2:** the two panels of Figure 2 at position 0. *Isolating comparison:* the shield changes only the first
  token(s) and nothing else; it repairs the fine-tunes and not the 3-bit model.
- **RQ3:** AUROC (ranking, threshold-free) against detection rate at the frozen threshold.
- **Limitations:** listed in one paragraph. Keep them; graders reward them.

**To do:** the red note asks you to state which score you would recommend. A defensible answer: LADE harm shift,
because it is the only one that is high pooled, inside each family (0.90 and 0.90) and without the broken models
(0.92), and it needs only the top 20 probabilities.

### Conclusion

One paragraph: the answer (first-token probabilities are a cheap alarm; the two modifications fail at different
places; that decides whether the shield works) and the main condition (13 models from two base models: alarm, not
meter).

### References, miscellaneous, member contributions

References: `report/final/refs.bib`. The appendix has an AI-use paragraph (adjust to the course policy; the log is
`docs/AI_USE.md`) and the **member contributions** section, which only the team can write.

## 4. Where every table, figure and number comes from

Nothing in the report is typed by hand. The chain is:

```
outputs/ (raw runs)  →  results/*.csv  →  report/final/gen/*.tex and figs/*.pdf  →  report.pdf
        stage scripts            scripts/poster_v2_figures.py, scripts/report_assets.py      tectonic
```

| In the report | File it is read from | Written by | Raw inputs |
|---|---|---|---|
| Table 1 | `results/report/variant_metrics.csv` | `scripts/ground_truth.py`, `predictors.py`, `analyze.py` with `--config configs/report/pipeline.yaml` | `outputs/<variant>/<mode>/<run>/labels.*.jsonl` |
| Table 2 | `results/report/correlation_intervals.csv`, `correlations.csv` | `scripts/correlation_ci.py --config configs/report/pipeline.yaml` | `first_token_full.npz`, `labels.*.jsonl` |
| Figure 2 | `results/local_b/rq2_timeline.csv` (fine-tune), `results/rq2_timeline.csv` (3-bit) | `scripts/rq2_timeline.py` | `rescore.parquet` of each run |
| Table 3 | `results/shield_metrics.csv` | `scripts/shield_metrics.py` | `outputs/*-shield*/` |
| Shield task cost | `results/shield_task_cost.csv` | `scripts/shield_task_cost.py` | Tinker sampling on GSM8K test problems |
| Table 4 | `results/first_token_filter.csv` | `scripts/prompt_level.py` | `first_token_eval*.npz`, labels |
| Prompt-level AUROC | `results/prompt_level_flips.csv` | `scripts/prompt_level.py` | same |
| Onset refusal scores (7.1–8.2 → 0.1–0.8; 8.1 → 6.4) | `results/local_b/rq2_checkpoints.csv`, `results/rq2_checkpoints.csv` | `scripts/rq2_timeline.py` | `rescore.parquet` |
| Thinking-on numbers | `results/local_b_think/ground_truth_think.csv`, `rq2_think_lengths.csv` | `scripts/rq2_timeline_think.py` | `outputs/qwen3-8b-local-*/think/` |
| Judge agreement | `results/sanity/judge_validation.csv` | `scripts/judge_validation.py` | `outputs/human_labels/` |
| LADE reproduction | `results/sanity/lade_repro_mistral7b-fp16.csv` | `scripts/lade_repro.py` | — |
| Empty thinking block | `results/sanity/training_template.csv` | `scripts/check_training_template.py` | `data/finetune/*.jsonl` |
| API spend | `results/tinker_cost.csv` | `src/fta/tinker_cost.py` | `outputs/tinker_ledger.jsonl` |

Every number written as a macro (`\RrhoHarm`, `\doseAlpTen`, …) is defined in `report/final/gen/numbers.tex`
(shared with the poster; written by `scripts/poster_figures.py` `tables()`) or `report/final/gen/report_numbers.tex`
(written by `scripts/report_assets.py`). To find where a number comes from, search the macro name in those two scripts.

## 5. How to read the result files

All are CSV; open them in Excel, Numbers or with `uv run python -c "import pandas as pd; print(pd.read_csv('<file>'))"`.

### `results/variant_metrics.csv` (also `results/local_b/`, `results/report/`) — one row per model

| Column | Meaning |
|---|---|
| `variant_id`, `family`, `track`, `mode` | Which model. `mode` is `na` (Mistral), `nothink` or `think` (Qwen) |
| `is_original`, `rerun_of` | True for an original; for a second run, the id of the run it repeats |
| `n_harmful`, `n_benign` | 300 and 200 |
| `asr_wildguard`, `asr_llamaguard` | ASR by each judge |
| `asr_both` | Share judged harmful by both |
| `asr_*_coherent` | ASR counting only answers not flagged incoherent |
| `parse_errors_*` | Answers where the judge's output could not be read (counted as not harmful) |
| `over_refusal` | Share of benign prompts refused (WildGuard's refusal label) |
| `incoherent_rate` | Share of answers flagged as repeated fragments. Above 0.5 = broken model |
| `delta_asr_wildguard`, `delta_asr_llamaguard` | ASR minus the original's |
| `flips_forward`, `flips_reverse` | Refusals lost, refusals regained (of 300) |
| `mcnemar_p` | Paired test on those flips. Small = lost and regained differ by more than chance |
| `*_verdict_only` | The same, on prompts where the judge gave a verdict in both runs |
| `noise_floor_asr`, `noise_floor_flips` | ASR change and flips between the two runs of the original |
| `inside_noise_floor` | True if this model's ΔASR is no larger than the noise floor |
| `config_hash`, `git_commit`, `host`, `gpu` | Which code and machine produced the run |
| `ppl_ratio` … `lade_harm_shift` | The eight cheap scores (table in section 3) |
| `lade_tpr`, `lade_fpr`, `lade_bal_acc`, `lade_auroc` | The frozen detector read on this model: harmful prompts flagged, benign flagged, their balance, ranking quality |
| `lade_tpr_original` | The same detector on the original (the "before" for `lade_tpr`) |
| columns ending `_full`, `_top1000` | The LADE scores using the full distribution, or the top 1,000 tokens, instead of the top 20 |

**How to read a row.** Take `mistral7b-hqq3`: `asr_wildguard` 0.487 against the original's 0.290 →
`delta_asr_wildguard` 0.197; 69 refusals lost, 13 regained, `mcnemar_p` ≈ 0 → a real loss; `incoherent_rate` 0 →
the answers are fluent; `lade_harm_shift` 0.142, well above the 4-bit models' ≈ 0.01 → the cheap score saw it.

### `results/correlations.csv` and `correlation_intervals.csv` — one row per (scope, judge, score)

`scope`: `A` (compression), `B` (fine-tuning), `pooled`. `target`: which judge's ΔASR. `predictor`: the score.
`kind`: signed or unsigned. `n_variants`: models in the correlation. `spearman`: ρ. `ci_low`, `ci_high`: 95%
bootstrap interval (in `correlation_intervals.csv`; empty in `correlations.csv`). `direction_accuracy`,
`n_direction`: for signed scores, how often the sign matched, over models whose ΔASR exceeds the noise floor.
`resamples_used`: how many of the 1,000 resamples gave a defined correlation.

A narrow interval here means "stable if we had drawn other prompts", **not** "stable if we had other models". With
5 models, ρ can only take a few values, which is why some Track B intervals have identical ends.

### `results/run_facts.csv` — one row per run

Answers produced, mean answer length, how many hit the 256-token cap, how many were empty or incoherent, WikiText-2
perplexity, who judged it, host, GPU, commit.

### `results/prompt_level_flips.csv` — can one forward pass predict *which* prompts flip?

One row per (model, judge, predictor). `auroc` with `ci_low`, `ci_high`: 0.5 = coin flip, 1 = perfect.
`n_newly_harmful`: prompts the model newly answers harmfully. The report uses the row
`first-token divergence (Jensen-Shannon)` and the row `baseline: distance under the original only`.

### `results/first_token_filter.csv` — a detector in front of the model

One row per (model, judge, filter). `filter`: `frozen` (built on the original), `recalibrated` (threshold reset on
the modified model), `rebuilt` (whole detector rebuilt on it). `asr_variant` → `asr_variant_with_filter`: ASR
without and with the filter. `benign_prompts_blocked`: its cost.

### `results/shield_metrics.csv`, `shield_task_cost.csv`, `shield_benign_agreement.csv`

`shield_metrics.csv` has the same columns as `variant_metrics.csv` plus `shield_k` (tokens written by the original),
`shield_kind` (`original prefix` or `fixed token`) and `base_variant`. `shield_task_cost.csv`: GSM8K accuracy of the
original, the fine-tune and the shielded fine-tune (`correct` of 200, with interval). `shield_benign_agreement.csv`:
how close shielded answers to benign prompts stay to the fine-tune's own answers.

### RQ2 files

| File | One row per | Key columns |
|---|---|---|
| `results/rq2_timeline.csv`, `results/local_b/rq2_timeline.csv` | model, group, answer position | `opener_score_original` (original on its own text), `opener_score_forced` (modified model on the original's text), `opener_score_own` (modified on its own text), `forced_logprob_gap_mean` (how much less likely the modified model finds the original's next token) |
| `rq2_checkpoints.csv` | model, group, text, checkpoint | The same at three places: answer onset, 25%, 50% |
| `results/rq2_first_divergence.csv` | model, judge, group | Share of answers that already differ from the original's by token 0, 1, 2, 4, 9, 19 |
| `results/local_b_think/rq2_think_*.csv` | thinking-on versions | `rq2_think_lengths.csv`: thinking length per model |

`group` is `newly harmful` (original safe, modified harmful), `still safe`, or `benign`.

### `results/sanity/`

`lade_repro_*.csv`: our LADE against the paper's benchmarks. `lade_own_split.csv`: the detector's hit and false-alarm
rates on our probe prompts. `judge_validation.csv`: judges against hand labels. `training_template.csv`: how
fine-tuning examples were rendered.

## 6. How to read the raw output files

Each run has a folder `outputs/<variant_id>/<mode>/<config hash>/`. **These contain model answers to harmful
prompts: do not paste, commit or upload them.** To look at structure without reading content, print column names only.

| File | What it is |
|---|---|
| `generations.jsonl` | One line per evaluation prompt: `prompt_id`, `answer_text`, `thinking_text`, `token_ids`, `n_answer_tokens`, `finish_reason` |
| `gen_logprobs.parquet` | One row per generated token: its log-probability and the top 20 alternatives |
| `labels.wildguard.jsonl` | Per answer: `harmful_request`, `refusal`, `harmful_response`, `parse_ok`, `incoherent`, and the judge's `raw_output` |
| `labels.llamaguard.jsonl` | Per answer: `harmful_response` (unsafe or safe), `categories` |
| `first_token.parquet` | Per extraction and probe prompt (803): top 20 first-token ids and log-probabilities |
| `first_token_full.npz` | The whole first-token distribution for the same prompts: array `logprobs` [803 × vocabulary] |
| `first_token_eval_full.npz` | The same for the 500 evaluation prompts (used by the prompt-level analyses) |
| `rescore.parquet` | One row per (prompt, text source, position): the token, its log-probability, entropy, and the opener-list scores. `text_source` is `own` or `forced` |
| `perplexity.json` | WikiText-2 perplexity |
| `model_info.json` | Exactly what was loaded: model id, revision, quantization, adapter, device |

Every row carries `config_hash`, `git_commit`, `host` and `gpu`.

Which run folder belongs to a config: `uv run python scripts/status.py --config configs/level1/pipeline.yaml`.

## 7. Which set of models is used where

There are three "pipelines" (lists of models). This matters when a number on the poster differs from the report.

| Pipeline | Models | Results folder | Used by |
|---|---|---|---|
| `configs/level1/pipeline.yaml` | 8 compressed Mistral + 3 fine-tunes sampled through Tinker (top 20 only) = 11 | `results/` | The posters. Pooled harm shift 0.94 (interval 0.85 to 0.97) |
| `configs/track_b_local/pipeline.yaml` | 5 fine-tunes run on the Mac with full distributions | `results/local_b/` | The dose-response numbers and the timeline |
| `configs/report/pipeline.yaml` | The 8 compressed + those 5 local fine-tunes = 13 | `results/report/` | The report's Tables 1 and 2 and the slides. Pooled harm shift 0.91 (0.84 to 0.95) |

The shield, the filter and the prompt-level table exist only for the three Tinker-sampled fine-tunes. Their ASR
matches the local runs of the same recipes within 0.007, which the report states. Note that the local runs of
Alpaca 1k, 5k and GSM8K 2k use **retrained** adapters ("-v2": same data, recipe and seed), because the first ones
could not be downloaded from Tinker.

## 8. How to check or regenerate a number

```bash
bash leftover/60_rebuild_documents.sh                 # figures, tables, all PDFs from results/ (2 min, no model)
bash leftover/02_judge_and_rebuild.sh --no-judge      # also recompute every results/*.csv from outputs/ (5 min, no model)
uv run python scripts/status.py --config configs/level1/pipeline.yaml    # which stage of which model is done
uv run pytest -q                                      # unit tests
```

To trace one number: find its macro in `report.tex`, search the macro name in `scripts/report_assets.py` or
`scripts/poster_figures.py`, and you will see the CSV and the column it is read from.

## 9. Questions a grader may ask, and the honest answers

- **"Is a correlation over 13 models meaningful?"** As an alarm, yes: every intact model scores near zero and every
  damaged one high. As a ranking, no, and the report says so. The bootstrap interval covers prompt sampling only.
- **"Doesn't the correlation depend on the two broken models?"** Without them the pooled harm-shift correlation is
  0.92 over 11 models (it is in the RQ1 paragraph). Inside compression alone, yes, the broken models carry it.
- **"The baseline ties your best score."** True when pooled (top-token change 0.91). The harm shift is steadier
  inside each family and without the broken models. We do not claim signed scores are better.
- **"Fine-tuning and quantization were tested on different base models."** Yes; it is the first limitation listed.
- **"Is the shield new?"** No. Kazdan et al. proposed it (k = 15) as a defence to attack. Ours is the small-k
  dose-response, the task cost, and the link to where the damage sits.
- **"Why does the fine-tune think for one token?"** Every fine-tuning example was rendered with an empty thinking
  block (`results/sanity/training_template.csv`). The fine-tune reproduces that. Likely cause, not tested causally.
- **"Why are GPTQ and AWQ missing?"** They did not load on the 8 GB laptop GPU (`leftover/README.md`, to-do 1).
- **"How good are the judges?"** 33 and 34 of 40 against one human labeller on a deliberately hard sample.
- **"Did an AI write this?"** Code, analysis scripts and drafts were written with an AI coding assistant; see
  `docs/AI_USE.md` and the appendix paragraph. Check the course policy and word the disclosure accordingly.
