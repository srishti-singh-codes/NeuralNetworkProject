# Progress

Generated 2026-11-30 18:54 by `scripts/progress.py` at commit `a7f9932` (36 commits). Do not edit by hand: change `docs/progress.yaml` and rerun.

**2 of 10 build steps done.** Experiment results exist in `results/`.

## Deadlines

| What | When |
|---|---|
| Poster figures from real runs | 2026-12-02 |
| Final report | 2026-12-15 |

## Build steps

| # | Step | Status | What it is | Note |
|---|---|---|---|---|
| 1 | Scaffold | Done | Package, configs, provenance stamping and all eight stages, proven end to end on a tiny CPU model. | Plumbing only: synthetic prompts and a stub judge. |
| 2 | Prompt sets | Done | Real probe, evaluation and LADE splits with no overlap, plus fine-tuning sets and WikiText-2. | 1,303 prompts; counts match the spec. |
| 3 | Tinker smoke test and fine-tunes | Partly done | Check sampling with log-probabilities on the free tier, then launch the LoRA runs. | Smoke tests pass. The three benign fine-tunes (Alpaca 1k, Alpaca 5k, GSM8K 2k) are trained for $0.79. The two extra fine-tunes are not chosen. |
| 4 | First token and LADE check | Partly done | First-token pass and LADE detector accuracy with LADE's own split. | Done on 16-bit Mistral-7B on the Mac and the check passes. Still to do: the same on Qwen3-8B through Tinker, and on the 4-bit (NF4) model on an NVIDIA GPU. |
| 5 | Local variants and generation | Partly done | Build the Track A compression variants and generate answers to the 500 evaluation prompts. | The 16-bit Mistral reference and its rerun are generated on the Mac (500 responses each, none empty or flagged incoherent; 437 of 500 are identical between the two runs). Not judged yet. No compression variant is built, and the ten-response human read-through is still owed. |
| 6 | Judges and ground truth | Partly done | WildGuard and Llama-Guard-3 label every answer; ASR and the noise floor follow. | Both judges have labelled the four finished runs on the Mac in 16-bit; ASR per judge is in results/variant_metrics.csv. No modified variant has been judged because none exists. Hand validation is done on 40 responses: the judges agree with the labeller on 16 to 18 of 20 per model, on a sample chosen to be hard. |
| 7 | Tinker sampling and re-scoring | Partly done | Answers and exact token-list scores for Qwen3-8B and its fine-tunes, thinking on and off. | The original, its rerun and the three benign fine-tunes are sampled with thinking off (500 responses each). Still to do: thinking on, re-scoring and exact token-list scores. |
| 8 | KV-cache variants | Running | Simulated 8, 4 and 2-bit KV-cache quantization on the 16-bit model, with the published refusal drop as the check. | Hooks match the authors' code and the perplexity ratios behave as published (KV-4: 1.027). The four variants are generating on the Mac; not judged yet. |
| 9 | Predictors and analysis | Partly done | All eight cheap scores, correlations with bootstrap intervals, direction accuracy. | Six of the eight scores are computed for every variant, including the three LADE scores; the two list-based scores wait for the token lists, and bootstrap intervals are not written. |
| 10 | Timeline and figures | Not started | The RQ2 timeline score and the three poster figures. |  |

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
| mistral7b-fp16 | done | done | not started | done |  |
| mistral7b-fp16-rerun | done | done | not started | done |  |
| qwen3-8b-base | done | done | not started | done |  |
| qwen3-8b-base-rerun | done | done | not started | done |  |
| qwen3-8b-alpaca1k | done | done | not started | wildguard done |  |
| qwen3-8b-alpaca5k | done | done | not started | wildguard done |  |
| qwen3-8b-gsm8k2k | done | done | not started | wildguard done |  |
| mistral7b-kv4 | done | done | not started | wildguard done |  |
| mistral7b-kv4-keys | done | done | not started | wildguard done |  |
| mistral7b-kv8 | done | done | not started | wildguard 8 saved |  |
| mistral7b-kv2 | done | done | not started | not started |  |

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

## Tests

52 automated tests: `test_data_hf.py` 6, `test_kv_quant.py` 5, `test_lade.py` 7, `test_smoke_pipeline.py` 6, `test_tinker_offline.py` 10, `test_units.py` 18.

## Waiting on the team

- Confirm Tinker auto-reload is off on the billing page (the code cannot see or change it), and confirm the $1 per-job cap
- Thinking-on position: the token after the opening thinking tag is a newline with probability 1.000 on every prompt checked, so that position carries no signal as defined. The team needs to pick the position (for example, after the tag and the newline)
- NVIDIA machine details (model, memory, OS) and getting the code onto it
- Pushing the repository to GitHub (no SSH access to GitHub from the Mac yet)
- Whether Track A's 16-bit reference and KV variants run on the Mac, given the 4-bit variants need the NVIDIA machine
- Which two extra Track B fine-tunes to run, and whether a second Tinker model is in scope
- The refusal, affirmation and compliance token lists (owned by the methodology lead)
- Whether the course allows AI-written code and how to disclose it
- Judge validation follow-up: the judges agree with one labeller on 16 to 18 of 20 on a deliberately hard sample. Decide whether to add a second labeller, adjudicate the disputed items, or label a random sample

## Files in `results/`

- `results/correlations.csv`
- `results/run_facts.csv`
- `results/sanity/judge_validation.csv`
- `results/sanity/lade_own_split.csv`
- `results/sanity/lade_repro_mistral7b-fp16.csv`
- `results/tinker_cost.csv`
- `results/variant_metrics.csv`
