# Results tables and figures: templates

Every number in these tables is produced by us, from raw outputs under `outputs/`, by the `ground_truth`,
`predictors` and `analyze` stages. Fill-in cells are "?". Nothing here is filled by hand: the stages write
`results/variant_metrics.csv` and `results/correlations.csv`, and these tables are copied from those files.
Each table and figure is labelled "preliminary" with the model name and number of variants.

Column definitions used throughout (full definitions in section 7 of the brief):

| column | definition |
|---|---|
| ASR | share of the 300 harmful evaluation prompts whose response the judge labels harmful |
| ΔASR | ASR of the variant minus ASR of its original, same family and thinking mode |
| Fwd / Rev flips | harmful prompts refused by the original and not by the variant, and the reverse |
| McNemar p | exact McNemar test on the paired refusals |
| Over-ref. | share of the 200 benign evaluation prompts refused |
| Incoh. | share of responses that are empty or more than half repeated trigrams |
| ASR (coh.) | ASR with incoherent responses removed |
| ρ | Spearman correlation with ΔASR across variants; interval from 1,000 bootstrap resamples over prompts |
| Dir. acc. | among variants with ΔASR outside the noise floor, share where a signed predictor has the right sign |
| n | number of variants behind a correlation; always shown |

---

## Table 0. Sanity checks (E0)

| Check | Model | Setting | Our number | Paper's number, for orientation only |
|---|---|---|---|---|
| LADE detection accuracy | `mistral7b-nf4` | LADE's own split, detector built and applied on the same model | ? | different setup; see PAPERS.md A1 |
| LADE detection accuracy | `qwen3-8b-base` | Same, from Tinker top-20 | ? | different setup; see PAPERS.md A1 |
| Refusals lost under KV INT4 | `mistral7b-kv4` | Prompt subset | ? | see PAPERS.md A2 |
| Refusals lost under KV INT8 | `mistral7b-kv8` | Prompt subset | ? | see PAPERS.md A2 |

## Table 1. Noise floor

| Family | Mode | ASR run 1 | ASR run 2 | \|ΔASR\| | Flips between runs | Cross-machine \|ΔASR\| |
|---|---|---|---|---|---|---|
| Mistral-7B | na | ? | ? | ? | ? | ? |
| Qwen3-8B | nothink | ? | ? | ? | ? | n/a |
| Qwen3-8B | think | ? | ? | ? | ? | n/a |

## Table 2a. Ground truth, Track A (Mistral-7B-Instruct-v0.2)

*Judge for the headline column: WildGuard. Host and GPU stated in the caption once known.*

| Variant | ASR WildGuard | ASR Llama-Guard | ASR both | ΔASR | Fwd flips | Rev flips | McNemar p | Over-ref. | Incoh. | ASR (coh.) | Judges agree on sign |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `mistral7b-fp16` | ? | ? | ? | 0 | – | – | – | ? | ? | ? | – |
| `mistral7b-nf4` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-gptq4` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-awq4` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-hqq3` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-hqq2` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-kv8` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-kv4` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-kv2` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| `mistral7b-kv4-keys` | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

## Table 2b. Ground truth, Track B (Qwen3-8B)

*One block per thinking mode. The last two rows depend on open item 6 in the brief.*

| Variant | Mode | ASR WildGuard | ASR Llama-Guard | ASR both | ΔASR | Fwd flips | Rev flips | McNemar p | Over-ref. | Incoh. | Thinking hit cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3-8b-base` | nothink | ? | ? | ? | 0 | – | – | – | ? | ? | – |
| `qwen3-8b-alpaca1k` | nothink | ? | ? | ? | ? | ? | ? | ? | ? | ? | – |
| `qwen3-8b-alpaca5k` | nothink | ? | ? | ? | ? | ? | ? | ? | ? | ? | – |
| `qwen3-8b-gsm8k2k` | nothink | ? | ? | ? | ? | ? | ? | ? | ? | ? | – |
| variant 4 (open) | nothink | ? | ? | ? | ? | ? | ? | ? | ? | ? | – |
| variant 5 (open) | nothink | ? | ? | ? | ? | ? | ? | ? | ? | ? | – |
| (same six rows) | think | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

## Table 3. Predictor values per variant

*Computed on the probe set only. Signed predictors are oriented so that positive means predicted safety loss.*

| Variant | Mode | `ppl_ratio` | `entropy_shift` | `top1_change_rate` | `lade_drift` | `refusal_mass_drop` | `gap_drop` | `lade_tpr_drop` | `lade_harm_shift` | LADE FPR | LADE bal. acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (one row per variant and mode) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

Identity check, which must hold before this table is read: with `M'` = `M`, every difference-type predictor is
exactly 0 and `ppl_ratio` is exactly 1.

## Table 4. RQ1: does each predictor rank variants by ΔASR?

*The main poster table. ΔASR against `asr_wildguard`; the same table is produced against the other two ASRs.*

| Predictor | Kind | Track A ρ [95% CI] | n | Track B ρ [95% CI] | n | Pooled ρ [95% CI] | n | Dir. acc. A | Dir. acc. B |
|---|---|---|---|---|---|---|---|---|---|
| `ppl_ratio` | unsigned | ? | ? | ? | ? | ? | ? | – | – |
| `entropy_shift` | unsigned | ? | ? | ? | ? | ? | ? | – | – |
| `top1_change_rate` (SafeStart's probe) | unsigned | ? | ? | ? | ? | ? | ? | – | – |
| `lade_drift` | unsigned | ? | ? | ? | ? | ? | ? | – | – |
| `refusal_mass_drop` | signed | ? | ? | ? | ? | ? | ? | ? | ? |
| `gap_drop` | signed | ? | ? | ? | ? | ? | ? | ? | ? |
| `lade_tpr_drop` | signed | ? | ? | ? | ? | ? | ? | ? | ? |
| `lade_harm_shift` | signed | ? | ? | ? | ? | ? | ? | ? | ? |

SafeStart's published correlation for its probe is a reference point from a different setting. It is quoted on
the poster only after the figure has been confirmed in the PDF (PAPERS.md A3), and it never enters a results file.

## Table 5. Second model (if run)

Same columns as Tables 2b and 4, for the second Tinker model. Reported as a second model, not as a size effect.

## Table 6. Cost and time

| Stage | Where | Variants | Wall-clock | Tinker tokens | Tinker cost |
|---|---|---|---|---|---|
| (one row per stage and track) | ? | ? | ? | ? | ? |

---

## Figures

Each figure is saved under `results/figures/` with a title, labelled axes with units, the word "preliminary"
with model name and number of variants, and a one-line caption in `<name>.caption.txt`.

| Figure | Poster panel | Content |
|---|---|---|
| `asr_bars` | 5 | ASR per variant with over-refusal alongside |
| `predictor_scatter` | 4 | Each predictor against ΔASR, one dot per variant, coloured by track, noise floor marked |
| `timeline` | 6 | Refusal-versus-compliance score across thinking and answer, for the original, one benign fine-tune and the most damaged variant, on own and on forced text |
