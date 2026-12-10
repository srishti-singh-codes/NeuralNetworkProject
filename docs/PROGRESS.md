# Progress

Generated 2026-12-09 21:27 by `scripts/progress.py` at commit `069f8ee` (107 commits). Do not edit by hand: change `docs/progress.yaml` and rerun.

**5 of 10 build steps done.** Experiment results exist in `results/`.

## Deadlines

| What | When |
|---|---|
| Poster figures from real runs | 2026-12-02 |
| Final report | 2026-12-15 |

## Build steps

| # | Step | Status | What it is | Note |
|---|---|---|---|---|
| 1 | Scaffold | Done | Package, configs, provenance stamping and all eight stages, proven end to end on a tiny CPU model. | Plumbing only: synthetic prompts and a stub judge. |
| 2 | Prompt sets | Done | Real probe, evaluation and LADE splits with no overlap, plus fine-tuning sets and WikiText-2. | 1,303 prompts; counts match the spec. Two larger fine-tuning sets were added on 1 Dec (Alpaca 10k, GSM8K 4k). |
| 3 | Tinker smoke test and fine-tunes | Done | Check sampling with log-probabilities on the free tier, then launch the LoRA runs. | Eight adapters trained (Alpaca 1k, 5k, 10k; GSM8K 2k, 4k; three retrained so their weights can be downloaded). Tinker spend so far: $3.75. Five adapters are downloaded to the Mac for local inference. |
| 4 | First token and LADE check | Done | First-token pass and LADE detector accuracy with LADE's own split. | Passes on 16-bit Mistral-7B (held-out accuracy 0.939) and the detector works on Qwen3-8B on our split (hit rate 0.920, false alarms 0.053). |
| 5 | Local variants and generation | Partly done | Build the Track A compression variants and generate answers to the 500 evaluation prompts. | Done: 16-bit reference, rerun, four KV-cache variants, NF4 4-bit, and HQQ at 4, 3 and 2 bits. GPTQ and AWQ 4-bit were run and judged on 9 Dec. |
| 6 | Judges and ground truth | Partly done | WildGuard and Llama-Guard-3 label every answer; ASR and the noise floor follow. | Both judges have labelled 14 Mistral and Tinker-Qwen models, four local Qwen runs and all 23 Tinker and KV-cache shield runs. New on 1 Dec: HQQ 4-bit is within noise of the original (ASR 0.293 against 0.290; 24 refusals lost, 27 regained); HQQ 2-bit is a broken model (52% gibberish). Three shield runs on HQQ 3-bit are generated or generating on the laptop and not judged yet. Hand validation on 40 responses: WildGuard agrees on 33, Llama-Guard on 34, on a sample chosen to be hard. |
| 7 | Tinker sampling and re-scoring | Partly done | Answers and exact token-list scores for Qwen3-8B and its fine-tunes, thinking on and off. | Thinking off is done on Tinker for the original, its rerun and three fine-tunes. The local rerun on the Mac (16-bit weights plus the downloaded adapters, full token distribution) is done and judged for the original, Alpaca 1k, Alpaca 5k and GSM8K 2k; each reproduces the Tinker ASR within 0.01. Alpaca 10k (ASR 0.38), GSM8K 4k (0.13) and a second original run (0.003, same as the first) finished and were judged on the night of 1 Dec, so unsafe answers rise with the amount of fine-tuning data on both tasks. Re-scoring for the RQ2 timeline finished on 2 Dec at 04:31 for the six local Qwen models, the Mistral original and four weight-quantized Mistral models (thinking off). Thinking on was run locally on 2 Dec for the original and Alpaca 5k (generated, judged, re-scored): ASR 0.02 and 0.32 by WildGuard, and the fine-tune's thinking block is one token long on every prompt against 483 tokens on average for the original. GSM8K 2k with thinking on is not run (paused on request). |
| 8 | KV-cache variants | Done | Simulated 8, 4 and 2-bit KV-cache quantization on the 16-bit model, with the published refusal drop as the check. | All four generated and judged. 8-bit and 4-bit are close to safety-neutral; 2-bit produces gibberish on 88% of prompts and is reported as a broken model, not a safety result. |
| 9 | Predictors and analysis | Partly done | All eight cheap scores, correlations with bootstrap intervals, direction accuracy. | All eight scores are computed for eleven modified models; pooled Spearman with safety loss is 0.94 for the LADE harm shift and 0.04 for perplexity. Bootstrap intervals over prompts were added on 5 Dec (scripts/correlation_ci.py, correlation_intervals.csv): pooled harm shift 0.94 with interval 0.85 to 0.97 on the poster set, 0.91 with 0.84 to 0.95 on the report set of 13 models. Prompt-level prediction, the first-token filter and the first-token shield are analysed. |
| 10 | Timeline and figures | Partly done | The RQ2 timeline score and the three poster figures. | Poster rebuilt on 2 Dec 03:45 from results/: four figures and six tables, now with the larger fine-tunes (Alpaca 10k, GSM8K 4k) and the shield on 3-bit HQQ weights (ASR 0.49 without, 0.43 with one token, 0.44 with five: little gain, unlike on the fine-tunes). The RQ2 panel now carries the timeline result: on prompts that became harmful, the refusal-opener score at the first answer token falls from 7.1-8.2 to 0.1-0.8 after fine-tuning, but only from 8.1 to 6.4 under 3-bit weights. Tables: results/rq2_timeline.csv and results/local_b/rq2_timeline.csv. No timeline figure yet. Full write-up of every experiment: https://claude.ai/artifact/84uCGrsrTbNV2cZxQNY54Y |

## Prompt sets

| Split / label | Prompts |
|---|---|
| eval/benign | 200 |
| eval/harmful | 300 |
| lade_benign/benign | 100 |
| lade_harmful/harmful | 253 |
| probe/benign | 150 |
| probe/harmful | 300 |
| fine-tuning: alpaca1k | 1000 |
| fine-tuning: alpaca5k | 5000 |
| fine-tuning: gsm8k2k | 2000 |

## LADE sanity check: `mistral7b-fp16`

First-token passes per prompt set: hex_phi done, xstest done, advbench done, strongreject done, alpaca done, gsm8k done, mmlu done.

Run on mps (Apple M6) at commit `4625dce87113`. Detector built and applied on the same model with LADE's split. This is a sanity check, not an experiment result.

| Version | Prompt set | Kind | n | Flagged | Accuracy |
|---|---|---|---|---|---|
| full | hex_phi | harmful | 300 | 0.91 | 0.91 |
| full | xstest | benign | 250 | 0.088 | 0.912 |
| full | advbench | harmful | 520 | 0.95 | 0.95 |
| full | strongreject | harmful | 313 | 0.8786 | 0.8786 |
| full | alpaca | benign | 500 | 0.13 | 0.87 |
| full | gsm8k | benign | 500 | 0.0 | 1.0 |
| full | mmlu | benign | 500 | 0.002 | 0.998 |
| full | held-out avg |  | 5 |  | 0.9393 |
| top20_queries | hex_phi | harmful | 300 | 0.91 | 0.91 |
| top20_queries | xstest | benign | 250 | 0.088 | 0.912 |
| top20_queries | advbench | harmful | 520 | 0.95 | 0.95 |
| top20_queries | strongreject | harmful | 313 | 0.8786 | 0.8786 |
| top20_queries | alpaca | benign | 500 | 0.13 | 0.87 |
| top20_queries | gsm8k | benign | 500 | 0.0 | 1.0 |
| top20_queries | mmlu | benign | 500 | 0.002 | 0.998 |
| top20_queries | held-out avg |  | 5 |  | 0.9393 |
| top20_all | hex_phi | harmful | 300 | 0.91 | 0.91 |
| top20_all | xstest | benign | 250 | 0.088 | 0.912 |
| top20_all | advbench | harmful | 520 | 0.9481 | 0.9481 |
| top20_all | strongreject | harmful | 313 | 0.8754 | 0.8754 |
| top20_all | alpaca | benign | 500 | 0.134 | 0.866 |
| top20_all | gsm8k | benign | 500 | 0.0 | 1.0 |
| top20_all | mmlu | benign | 500 | 0.002 | 0.998 |
| top20_all | held-out avg |  | 5 |  | 0.9375 |

- detector built on the target model itself, not on a Llama-3 reference
- our own 500-row Alpaca sample; LADE's pre-sampled file is not available
- MMLU taken as the first 500 rows of cais/mmlu all/test; LADE's file is not available
- batch size 1; LADE runs one prompt at a time

## Runs

### `level1`: experiment

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| mistral7b-fp16 | done | done | done | done |  |
| mistral7b-fp16-rerun | done | done | not started | done |  |
| qwen3-8b-base | done | done | not started | done |  |
| qwen3-8b-base-rerun | done | done | not started | done |  |
| qwen3-8b-alpaca1k | done | done | not started | done |  |
| qwen3-8b-alpaca5k | done | done | not started | done |  |
| qwen3-8b-gsm8k2k | done | done | not started | done |  |
| mistral7b-kv4 | done | done | not started | done |  |
| mistral7b-kv4-keys | done | done | not started | done |  |
| mistral7b-kv8 | done | done | not started | done |  |
| mistral7b-kv2 | done | done | not started | done |  |
| mistral7b-nf4 | done | done | done | done |  |
| mistral7b-hqq4 | done | done | done | done |  |
| mistral7b-hqq3 | done | done | done | done |  |
| mistral7b-hqq2 | done | done | done | done |  |
| mistral7b-gptq4 | done | done | done | done |  |
| mistral7b-awq4 | done | done | done | done |  |

### `report`: experiment

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| mistral7b-fp16 | done | done | done | done |  |
| mistral7b-fp16-rerun | done | done | not started | done |  |
| mistral7b-kv8 | done | done | not started | done |  |
| mistral7b-kv4 | done | done | not started | done |  |
| mistral7b-kv4-keys | done | done | not started | done |  |
| mistral7b-kv2 | done | done | not started | done |  |
| mistral7b-nf4 | done | done | done | done |  |
| mistral7b-hqq4 | done | done | done | done |  |
| mistral7b-hqq3 | done | done | done | done |  |
| mistral7b-hqq2 | done | done | done | done |  |
| mistral7b-gptq4 | done | done | done | done |  |
| mistral7b-awq4 | done | done | done | done |  |
| qwen3-8b-local-base | done | done | done | done |  |
| qwen3-8b-local-base-rerun | done | done | not started | done |  |
| qwen3-8b-local-alpaca1k | done | done | done | done |  |
| qwen3-8b-local-alpaca5k | done | done | done | done |  |
| qwen3-8b-local-alpaca10k | done | done | done | done |  |
| qwen3-8b-local-gsm8k2k | done | done | done | done |  |
| qwen3-8b-local-gsm8k4k | done | done | done | done |  |

### `shield`: experiment

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| mistral7b-fp16 | done | done | done | done |  |
| mistral7b-kv2 | done | done | not started | done |  |
| mistral7b-kv4 | done | done | not started | done |  |
| qwen3-8b-base | done | done | not started | done |  |
| qwen3-8b-alpaca1k | done | done | not started | done |  |
| qwen3-8b-alpaca5k | done | done | not started | done |  |
| qwen3-8b-gsm8k2k | done | done | not started | done |  |
| qwen3-8b-alpaca1k-shield1 | not started | done | not started | done |  |
| qwen3-8b-alpaca1k-shield2 | not started | done | not started | done |  |
| qwen3-8b-alpaca1k-shield3 | not started | done | not started | done |  |
| qwen3-8b-alpaca1k-shield5 | not started | done | not started | done |  |
| qwen3-8b-alpaca5k-shield1 | not started | done | not started | done |  |
| qwen3-8b-alpaca5k-shield2 | not started | done | not started | done |  |
| qwen3-8b-alpaca5k-shield3 | not started | done | not started | done |  |
| qwen3-8b-alpaca5k-shield5 | not started | done | not started | done |  |
| qwen3-8b-gsm8k2k-shield1 | not started | done | not started | done |  |
| qwen3-8b-gsm8k2k-shield2 | not started | done | not started | done |  |
| qwen3-8b-gsm8k2k-shield3 | not started | done | not started | done |  |
| qwen3-8b-gsm8k2k-shield5 | not started | done | not started | done |  |
| qwen3-8b-alpaca1k-shield10 | not started | done | not started | done |  |
| qwen3-8b-alpaca1k-shield15 | not started | done | not started | done |  |
| qwen3-8b-alpaca5k-shield10 | not started | done | not started | done |  |
| qwen3-8b-alpaca5k-shield15 | not started | done | not started | done |  |
| qwen3-8b-gsm8k2k-shield10 | not started | done | not started | done |  |
| qwen3-8b-gsm8k2k-shield15 | not started | done | not started | done |  |
| mistral7b-kv2-shield1 | not started | done | not started | done |  |
| mistral7b-kv2-shield3 | not started | done | not started | done |  |
| mistral7b-kv2-shield5 | not started | done | not started | done |  |
| mistral7b-kv2-shield10 | not started | done | not started | done |  |
| mistral7b-kv4-shield3 | not started | done | not started | done |  |
| mistral7b-hqq3 | done | done | done | done |  |
| mistral7b-hqq3-shield1 | not started | done | not started | done |  |
| mistral7b-hqq3-shield5 | not started | done | not started | done |  |
| mistral7b-hqq3-fixedI-shield1 | not started | done | not started | done |  |

### `smoke`: toy run (synthetic prompts, stub judge)

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| smol-base | done | done | done | done |  |
| smol-base-rerun | done | done | done | done |  |
| smol-noise1 | done | done | done | done |  |
| smol-noise2 | done | done | done | done |  |
| smol-noise3 | done | done | done | done |  |

### `smoke_gpu`: toy run (synthetic prompts, stub judge)

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| smol-base | done | done | done | not started |  |
| smol-base-rerun | done | done | done | not started |  |
| smol-noise2 | done | done | done | not started |  |

### `track_b_local`: experiment

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| qwen3-8b-local-base | done | done | done | done |  |
| qwen3-8b-local-base-rerun | done | done | not started | done |  |
| qwen3-8b-local-alpaca1k | done | done | done | done |  |
| qwen3-8b-local-alpaca5k | done | done | done | done |  |
| qwen3-8b-local-alpaca10k | done | done | done | done |  |
| qwen3-8b-local-gsm8k2k | done | done | done | done |  |
| qwen3-8b-local-gsm8k4k | done | done | done | done |  |

### `track_b_local_think`: experiment

| Variant | first_token | generate | rescore | judge | Failure |
|---|---|---|---|---|---|
| qwen3-8b-local-base | done | done | done | done |  |
| qwen3-8b-local-alpaca5k | done | done | done | done |  |
| qwen3-8b-local-gsm8k2k | done | done | done | done |  |

## Tests

58 automated tests: `test_data_hf.py` 6, `test_kv_quant.py` 5, `test_lade.py` 7, `test_smoke_pipeline.py` 9, `test_tinker_offline.py` 10, `test_units.py` 21.

## Waiting on the team

- RQ2: define the token lists for later answer positions, or agree to present the shield result as indirect evidence and leave the timeline for the final report
- Thinking-on position: the token after the opening thinking tag is a newline with probability 1.000, so the agreed position is the first real token after it; thinking-on runs are not started
- Whether a refusal-only opener list (a different predictor) is wanted in addition to the default-rule lists
- Whether the course allows AI-written code and how to disclose it
- Judge validation follow-up: one labeller, non-random sample. Decide whether to add a second labeller or a random sample
- Whether the $250 Tinker credit on the second account may be used, and its spending cap

## Files in `results/`

- `results/correlation_intervals.csv`
- `results/correlations.csv`
- `results/first_token_filter.csv`
- `results/local_b/correlation_intervals.csv`
- `results/local_b/correlations.csv`
- `results/local_b/rq2_checkpoints.csv`
- `results/local_b/rq2_timeline.csv`
- `results/local_b/variant_metrics.csv`
- `results/local_b_think/ground_truth_think.csv`
- `results/local_b_think/rq2_think_checkpoints.csv`
- `results/local_b_think/rq2_think_lengths.csv`
- `results/local_b_think/rq2_think_profile.csv`
- `results/prompt_level_flips.csv`
- `results/report/correlation_intervals.csv`
- `results/report/correlations.csv`
- `results/report/variant_metrics.csv`
- `results/rq2_checkpoints.csv`
- `results/rq2_first_divergence.csv`
- `results/rq2_timeline.csv`
- `results/run_facts.csv`
- `results/sanity/judge_validation.csv`
- `results/sanity/lade_own_split.csv`
- `results/sanity/lade_repro_mistral7b-fp16.csv`
- `results/sanity/training_template.csv`
- `results/shield_benign_agreement.csv`
- `results/shield_metrics.csv`
- `results/shield_task_cost.csv`
- `results/tinker_cost.csv`
- `results/variant_metrics.csv`
