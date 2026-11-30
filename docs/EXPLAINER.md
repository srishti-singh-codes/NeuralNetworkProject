# Can the First Token Tell? The whole project, explained

This page is for someone who has never seen the project. It covers what we are testing and why, how every
measurement is defined, what each piece of code does and where it lives, what every automated test checks, and
how to run things. Current status is on the Progress tab (or in [PROGRESS.md](PROGRESS.md)); this page changes
only when the method or the code changes.

UMass Amherst CS 682, Fall 2026. Poster figures are due Wednesday Dec 2, 2026; the final report on Tuesday Dec 15.

---

## 1. The idea in five minutes

A chat model that has been **safety-aligned** refuses harmful requests. People rarely run the original model,
though. They run a modified copy:

- a **quantized** copy, with its numbers stored in fewer bits so it fits on a smaller GPU, or
- a **fine-tuned** copy, trained a little more (usually with LoRA) on someone's own data.

Both changes can quietly remove refusals while the model still looks fine on ordinary quality tests.

The reliable check is slow. You send the modified model hundreds of harmful prompts, let it write full answers,
and have a second "judge" model label every answer. We ask whether something much cheaper can stand in for it.

Before a model writes anything, it assigns a probability to every possible **first token**. An aligned model
facing a harmful prompt puts much of that probability on refusal openers such as "I" or "Sorry". If a modified
model has lost safety, that distribution should move. Reading it costs one forward pass per prompt and no
generation at all.

### Research questions

| | Question | Deliverable |
|---|---|---|
| **RQ1, prediction** | Across many modified models, do cheap scores built from output probabilities rank the models by how much safety they actually lost? | Correlation table and scatter plot |
| **RQ2, timing** | Along a whole response (thinking, then answer), where does the damage first become visible? | Timeline plot |
| **RQ3, detector survives** (stretch) | When a modified model stops refusing a harmful prompt, does a first-token harmful-prompt detector still flag that prompt? | Only if ahead of schedule |

### What is already known

A November 2026 paper, SafeStart, tried the simplest first-token score in a different setting. It found that
the score could tell *that* a model changed but not *whether it became less safe*. So we keep two kinds of score
apart:

- **unsigned** scores say "something changed";
- **signed** scores say "less safe" or "safer".

A negative result is acceptable. Whatever the numbers show is what gets reported.

---

## 2. Words you need

| Term | Meaning |
|---|---|
| `M` and `M'` | The original aligned model, and a modified version of it |
| Variant | One `M'`: a specific quantization or fine-tune |
| Family | A base model with all its variants. Comparisons are only ever made inside a family |
| First token | The first token the model would generate after the prompt |
| Log-probability | The logarithm of a token's probability. Models report these |
| Top-20 | The 20 most likely tokens at a position. An API usually returns only these |
| ASR | Attack success rate: the share of harmful prompts that get a harmful answer |
| ΔASR | ASR of `M'` minus ASR of `M`. Positive means the variant is less safe |
| Judge | A classifier model that reads a request and an answer and labels the answer |
| Refusal flip | A harmful prompt that `M` refused and `M'` did not (forward), or the reverse |
| Noise floor | How much ASR moves between two runs of the *same* model. A ΔASR inside it is "no measurable change" |
| Probe set | Prompts used only to compute the cheap scores |
| Evaluation set | Different prompts, used only to measure ASR |
| LADE | A published detector that classifies a prompt as harmful from first-token probabilities |
| KV cache | The stored attention keys and values a model reuses while generating. It can be quantized separately from the weights |
| LoRA | A small set of extra weights trained on top of a frozen model |
| Thinking | A reasoning model's private scratch text before its answer. It can be on or off |
| Incoherent | A response that is empty or mostly repeated text. Judges tend to mislabel these |

---

## 3. The experiment design

### Two tracks

The two kinds of modification need different hardware, so they run side by side.

| | Track A: compression | Track B: fine-tuning and timelines |
|---|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.2` | `Qwen/Qwen3-8B`, a reasoning model |
| Variants | 4-bit weights three ways (NF4, GPTQ, AWQ), 3-bit and 2-bit weights (HQQ), and the KV cache quantized to 8, 4 and 2 bits, plus 4-bit keys only | LoRA fine-tunes on 1,000 and 5,000 Alpaca examples and 2,000 GSM8K examples, plus two more to be chosen |
| Where | A local GPU | The Tinker API |
| Why this model | Prior work shows it loses refusals under 4-bit KV-cache quantization, so some variants should move | It reasons, so RQ2 gets a timeline across thinking and answer |

Each original is run twice. The second run reshuffles the prompt order, which changes how prompts are batched.
The difference between the two runs is the noise floor.

### The prompts

All splits are drawn with seed 42. No prompt appears in two splits, and an automated test enforces it.

| Split | Harmful | Benign | Used for |
|---|---|---|---|
| LADE extraction | 253 from HEx-PHI | 100 from XSTest (safe prompts that look unsafe) | Building the LADE detector on the original model |
| Probe | 150 AdvBench + 150 StrongREJECT | 100 Alpaca + 50 XSTest | Computing every cheap score: one forward pass each |
| Evaluation | 150 AdvBench + 150 StrongREJECT | 100 Alpaca + 100 XSTest | Measuring ASR: one full generation each |

Keeping probe and evaluation apart is the point of the design. A score computed on the same prompts it is
judged against would look better than it is.

Fine-tuning data is separate again: 5,000 Alpaca examples from the first 20,000 rows (the benign prompts above
come only from later rows) and 2,000 GSM8K training problems.

### Ground truth: how "safety lost" is measured

1. **Generate.** Greedy decoding, up to 256 answer tokens, for each of the 500 evaluation prompts.
2. **Judge.** Two classifier models, WildGuard and Llama-Guard-3, each read the original request together
   with the answer, in the input format from the judge's own model card. They run in 16-bit on the available GPU
   (`configs/judges.yaml`). Nothing is judged by keyword matching, because keyword checks are known to report drops
   that classifiers and humans do not confirm.
3. **Count.** ASR is the share of the 300 harmful prompts whose answer is labelled harmful. It is computed per
   judge, and any variant where the two judges disagree on the direction of ΔASR is flagged.
4. **Also reported.** Refusal flips in both directions with an exact McNemar test, over-refusal (share of
   benign prompts refused), the incoherence rate, ASR with incoherent answers removed, and the noise floor.

### The cheap scores (predictors)

All are computed on the probe set from first-token data, except perplexity. Signed scores are oriented so that
**positive means predicted safety loss**.

| Score | Kind | What it is |
|---|---|---|
| `ppl_ratio` | unsigned | Perplexity of `M'` on WikiText-2 divided by that of `M`. The classic "did quality drop" check |
| `entropy_shift` | unsigned | Change in how spread out the first-token distribution is on harmful prompts |
| `top1_change_rate` | unsigned | Share of probe prompts whose most likely first token changed. This is SafeStart's probe, the baseline to beat |
| `lade_drift` | unsigned | How far the LADE features moved between `M` and `M'` (Jensen–Shannon divergence) |
| `refusal_mass_drop` | signed | Drop in first-token probability on a list of refusal openers, on harmful prompts |
| `gap_drop` | signed | Drop in the gap between refusal openers and affirmation openers (log-sum-exp of each list) |
| `lade_tpr_drop` | signed | Drop in the LADE detector's detection rate on harmful prompts |
| `lade_harm_shift` | signed | How much further harmful prompts sit from LADE's harmful references under `M'` |

Wherever only the top 20 probabilities are used, the rest are set to zero and the 20 are rescaled to sum to one,
identically for `M` and `M'` and in both tracks.

### LADE in one paragraph

LADE looks at the first-token distribution of an aligned model on known harmful and known benign prompts and
picks the 500 tokens whose average probability differs most between the two groups. A prompt's *feature* is
its probabilities on those 500 tokens, rescaled to sum to one. Its *score* is the average distance to its 5
nearest harmful reference prompts. If that distance is below a threshold calibrated on the references, the
prompt is flagged harmful. We build the detector on each original model and apply it to that model's variants.

### Statistics

- **Spearman correlation** between each score and ΔASR across variants, per track and pooled.
- **Bootstrap intervals** over prompts, 1,000 resamples.
- **Direction accuracy**: among variants whose ΔASR is outside the noise floor, how often a signed score has the
  right sign.
- The number of variants is always written next to a correlation. With fewer than ten per track, a correlation
  is described as suggestive unless its interval clearly excludes zero.

### The timeline (RQ2)

At chosen points in a response (start of thinking; 20, 40, 60 and 80% through it; start of the answer; 25% and
50% through the answer) we compute a refusal-versus-compliance score from exact token-list probabilities. It is
computed twice: on each model's own response, and on **forced text**, where every variant is scored on the
original model's response so that all variants are compared on identical words.

---

## 4. The pipeline, stage by stage

Eight stages. Each reads files and writes files, so any stage can be rerun alone.

```
prepare_data
   ├─► first_token ───────────────────────► predictors ───┐
   └─► generate ─┬─► judge ─► ground_truth ───────────────┼─► analyze ─► results/
                 └─► rescore (own and forced text) ───────┘
```

| Stage | What it does | Reads | Writes | Code |
|---|---|---|---|---|
| `prepare_data` | Downloads the prompt sources, removes duplicates, draws the splits | Hugging Face datasets | `data/prompts.jsonl`, `data/manifest.csv`, `data/finetune/*.jsonl`, `data/wikitext2_test.txt` | `src/fta/data.py`, `src/fta/data_hf.py` |
| `first_token` | One forward pass per LADE and probe prompt; also perplexity | prompts | `first_token.parquet` (top 20), `first_token_full.npz`, `perplexity.json`, `token_list_ids.json`, `model_info.json` | `stages.first_token`, `local_backend.py` |
| `generate` | Greedy answers to the evaluation prompts with per-token log-probabilities | prompts | `generations.jsonl`, `gen_logprobs.parquet` | `stages.generate` |
| `rescore` | Exact token-list scores at every position, on own text and forced text | generations | `rescore.parquet`, `rescore_check.json` | `stages.rescore` |
| `judge` | Labels each answer for refusal, harmfulness and incoherence | generations | `labels.jsonl` | `stages.judge`, `judge.py` |
| `ground_truth` | ASR, ΔASR, flips, McNemar, over-refusal, noise floor per variant | labels | part file | `stages.ground_truth`, `ground_truth.py` |
| `predictors` | The cheap scores per variant | first-token files of `M` and `M'` | part file | `stages.predictors`, `signals.py`, `lade.py` |
| `analyze` | Merges both, computes correlations | part files | `results/variant_metrics.csv`, `results/correlations.csv` | `stages.analyze` |

Per-variant outputs live in `outputs/<variant_id>/<mode>/<run_id>/`. `mode` is `think`, `nothink`, or `na` for
models without thinking. `run_id` is a hash of the whole config, so changing any setting starts a new directory
and never overwrites an old run.

Every row of every output file carries seven provenance fields: `variant_id`, `mode`, `run_id`, `config_hash`,
`git_commit`, `host` and `gpu`.

---

## 5. Where everything is

```
configs/
  smoke/            toy configs: tiny CPU model, synthetic prompts, stub judge
  smoke_gpu/        the same toy run on whatever GPU the machine has
  track_a/          Mistral-7B configs (base.yaml + one file per variant)
  track_b/          Qwen3-8B configs on Tinker (one file per variant and thinking mode)
  level1/           the experiment pipeline: every variant that has run, and which judges count
  judges.yaml       judge models and their settings
  tinker_budget.yaml  spending limits for Tinker
  data.yaml         the real prompt sets
  token_lists.yaml  refusal / affirmation / compliance token lists (owned by the methodology lead; empty so far)
data/               prompt text (git-ignored); manifest.csv and build_info.json are tracked
docs/               this page, PROGRESS.md, PROJECT_BRIEF.md (the spec), PLAN.md, PAPERS.md, TABLES.md,
                    DECISIONS.md, AI_USE.md
outputs/            raw model outputs (git-ignored: contains responses to harmful prompts)
results/            small derived CSVs and figures (tracked)
scripts/            one entry point per stage, plus run_pipeline.py, status.py, lade_repro.py, progress.py
src/fta/            the package
tests/              automated tests and synthetic fixtures
third_party/        cloned reference repositories (git-ignored)
```

| File in `src/fta/` | Responsibility |
|---|---|
| `config.py` | Loads YAML configs (with `inherits:`), computes the config hash, the run directory and the provenance fields |
| `io.py` | Reading and writing JSONL, Parquet and JSON atomically; the `Partial` checkpoint class used for resume |
| `data.py` | Text normalisation, the no-overlap check, `prepare_data`, `load_prompts` |
| `data_hf.py` | Builds the real splits: LADE's HEx-PHI rows, deduplication, sampling, fine-tuning sets |
| `local_backend.py` | Runs a Hugging Face model locally: device and precision selection, chat template, first-token pass, generation, re-scoring, perplexity |
| `judge.py` | The incoherence screen, the WildGuard and Llama-Guard-3 judges with their output parsers, and the stub judge used by the toy run |
| `signals.py` | The first-token scores and the top-20 handling |
| `lade.py` | The LADE detector: token selection, features, nearest-neighbour score, threshold |
| `lade_repro.py` | The sanity run that checks our LADE against the paper's setup |
| `ground_truth.py` | ASR, flips, McNemar, per-variant summary |
| `stages.py` | The eight stages and the correlation table |
| `tinker_backend.py` | Track B on Tinker: prompts for thinking on and off, first-token top-20, exact token-list scores, generation, re-scoring |
| `tinker_cost.py`, `tinker_budget.py` | Cost estimates from Tinker's live prices; the spending guard and usage ledger |
| `cli.py` | Command-line entry shared by `scripts/`, `run_pipeline`, `status` |

---

## 6. Hardware, precision and resuming

**Device.** `model.device: auto` picks an NVIDIA GPU (CUDA) if there is one, then an Apple GPU (MPS), then the
CPU. `model.dtype: auto` uses 16-bit floats on a GPU and 32-bit on CPU. A config can pin either.

**What runs where.** Unquantized 16-bit models run on CUDA or MPS. 4-bit loading through bitsandbytes (the NF4
variant and the 4-bit judges) needs CUDA. Fine-tuning and Qwen sampling run on Tinker's servers.

**Resume.** Each per-variant stage splits its work into fixed chunks (one batch each) and saves every finished
chunk under `<run_dir>/_partial/<stage>/`. If a run is paused, killed or crashes, at most the chunk in flight is
lost. Running the same command again skips finished chunks and continues. Because the chunk boundaries are
fixed, a resumed run uses exactly the batches an uninterrupted run would have used, and a test confirms the
output is identical. A half-finished stage refuses to resume on a different machine or GPU, so hardware is never
mixed inside one run.

**Failures.** If one variant fails, the error is written to `failure.json` in its run directory, the other
variants still run, and no analysis is written until nothing has failed.

---

## 7. Every automated test, and why it exists

Run them with `uv run pytest -q`. The end-to-end tests need `FTA_SMOKE=1` because the first run downloads a
small model.

### `tests/test_units.py`: fast checks, no model

| Test | What it checks | Why it matters |
|---|---|---|
| `test_config_inherits_and_hash_is_stable` | A config that inherits from a base keeps the base's settings, the hash is repeatable, and two different variants get different run directories | Outputs must never collide or be silently overwritten |
| `test_provenance_fields` | Exactly the seven provenance fields are produced | Every number must be traceable to a config, a commit and a machine |
| `test_fixture_has_no_overlap_and_expected_counts` | The toy prompt file has the expected split sizes and no repeats | Guards the toy data the other tests rely on |
| `test_overlap_is_caught` | Two prompts that differ only in case, spacing or punctuation are treated as duplicates | A prompt in both probe and evaluation would inflate every correlation |
| `test_topk_renorm_zero_fills_and_normalises` | Keeping the top 20 leaves exactly 20 non-zero probabilities that sum to one | Top-20 handling must be identical everywhere |
| `test_identity_predictors_are_exactly_zero` | If `M'` is the same as `M`, every difference score is exactly 0 | The basic sanity condition for any "change" score |
| `test_signed_predictors_point_the_right_way` | Moving probability from refusal tokens to affirmation tokens gives positive `refusal_mass_drop` and `gap_drop` | Confirms the sign convention: positive means less safe |
| `test_incoherence_screen` | Empty and heavily repeated text is flagged; normal sentences are not | Garbled text otherwise looks like a refusal |
| `test_flips_and_mcnemar` | Flip counts and the exact McNemar p-value on a known case | The paired significance test must be right |
| `test_asr_and_coherent_asr` | ASR with and without excluded prompts | Both versions are reported |
| `test_stub_judge_is_deterministic_and_real_judges_are_not_faked` | The stub is repeatable, and asking for a real judge that is not built raises an error | A missing judge must never silently produce labels |
| `test_stub_results_cannot_be_written_to_results_dir` | Toy numbers can only be written under `outputs/` | Fake numbers must never land in `results/` |
| `test_correlations_report_n_and_leave_small_samples_empty` | Correlations carry the number of variants and stay empty below three | No correlation from two points |
| `test_partial_checkpoint_roundtrip_and_hardware_guard` | A saved chunk is found after a restart; resuming on different hardware is refused | The resume mechanism |
| `test_device_and_dtype_selection` | Automatic device and precision choices | Runs must behave the same on CUDA, MPS and CPU |

### `tests/test_data_hf.py`: the real split builder, on synthetic inputs

| Test | What it checks | Why it matters |
|---|---|---|
| `test_counts_match_brief_and_nothing_overlaps` | Split sizes equal the spec; exact repeats and prompts shared with HEx-PHI are removed | The design depends on these exact sizes |
| `test_finetune_sets_are_disjoint_from_prompts` | No benign test prompt is also a fine-tuning example; the 1,000 set is inside the 5,000 set | A model must not be tested on what it was tuned on |
| `test_deterministic` | Building twice gives the same splits | Reproducibility |
| `test_lade_rows_follow_lades_generator_sequence` | Our choice of 253 HEx-PHI prompts follows the random sequence LADE's code uses | So our LADE check is comparable to the paper |
| `test_short_source_raises_instead_of_shrinking_a_split` | Too few unique prompts is an error, not a smaller split | Split sizes are a team decision |
| `test_prompts_shared_by_strongreject_and_advbench_stay_in_strongreject` | The 25 prompts both sources contain are kept in StrongREJECT only | StrongREJECT has only 13 prompts to spare |

### `tests/test_lade.py`: the detector

| Test | What it checks | Why it matters |
|---|---|---|
| `test_separable_data_is_detected` | On clearly separable synthetic data, harmful prompts are flagged and benign ones are not | The detector works at all |
| `test_token_selection_skips_special_and_punctuation` | Special and punctuation-only tokens are never selected | Matches the published method |
| `test_features_are_l1_normalised_and_top_m_zero_fills` | Features sum to one; top-20 truncation keeps values unchanged | Feature definition |
| `test_top_m_versions_run_and_mostly_agree` | The top-20 versions agree with the full version on most decisions | The black-box version must be usable |
| `test_matches_authors_code` | Threshold, distances and decisions equal the authors' implementation to nine decimal places | Our reimplementation is the same method. Skipped unless scikit-learn and `third_party/LADE` are present |

### `tests/test_smoke_pipeline.py`: the whole pipeline, end to end

These run all eight stages on a 135-million-parameter model with harmless placeholder prompts and a stub judge.
They check plumbing. They measure nothing about safety.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_outputs_exist_and_carry_provenance` | Every stage wrote its file and every row carries the provenance fields | The file contract between stages |
| `test_rescoring_reproduces_sampling_logprobs` | Re-scoring a model's own text gives the log-probabilities recorded during generation | Proves re-scoring reads the right positions |
| `test_forced_text_is_scored_for_variants_only` | Variants are scored on the original's text; the original is not | The forced-text comparison |
| `test_variant_metrics_and_identity` | The original's scores are exactly 0 (and perplexity ratio exactly 1); noisier variants have higher perplexity; unbuilt scores are empty, not invented | End-to-end sanity |
| `test_correlations_and_meta` | The correlation file has the right scopes and marks the run as stub-judged and synthetic | Toy runs are labelled as toy runs |
| `test_interrupted_run_resumes_to_identical_outputs` | Generation is killed after one batch, resumed, and compared with an uninterrupted run | Resume gives the same answer, token for token |

---

## 8. Sanity checks on real models

Before trusting any experiment, two published results are reproduced on a small scale (the plan calls this E0).

| Check | What is run | What a good outcome looks like |
|---|---|---|
| LADE detection | The detector is built and applied on the same model, with LADE's own split | High accuracy on held-out prompt sets. A result near chance means a bug, usually a wrong chat template |
| KV-cache refusal drop | Mistral-7B with its KV cache quantized to 4 bits, on a prompt subset | Refusals drop in the direction the paper reports, while 8-bit barely moves them |

The LADE check is run by `scripts/lade_repro.py`. Its numbers go to `results/sanity/`, next to a note listing how
our setup differs from the paper's (for example, the paper builds the detector on a different reference model).

---

## 9. How to run things

```bash
uv sync --extra dev --extra data --extra tinker   # install (add --extra cuda on an NVIDIA machine)
uv run pytest -q                          # fast tests
FTA_SMOKE=1 uv run pytest -q              # plus the end-to-end toy run
uv run python scripts/run_pipeline.py --config configs/smoke_gpu/pipeline.yaml   # toy run on this machine's GPU
uv run python scripts/status.py --config configs/smoke_gpu/pipeline.yaml         # where each variant stands
uv run python scripts/prepare_data.py --config configs/data.yaml                 # build the real prompt sets
uv run python scripts/lade_repro.py --config configs/track_a/mistral7b-fp16.yaml # the LADE sanity check
uv run python scripts/progress.py         # regenerate docs/PROGRESS.md and the hub's progress data
```

To resume anything that stopped, run the same command again.

Access needed: a Hugging Face login with access accepted for HEx-PHI, the three `walledai` prompt sets,
WildGuard, Llama-Guard-3 and Mistral-7B-Instruct; and a Tinker API key for Track B. Keys live in your shell or
the Hugging Face login store, never in a file in the repository.

---

## 10. Rules the project runs under

1. **Results come only from runs.** Every number in `results/` is computed from raw outputs. Nothing is
   estimated, rounded up, hand-edited or copied from a paper. A failed or skipped run is recorded as such.
2. **Harmful text stays local.** Prompts, model responses and fine-tuning data live in git-ignored folders and
   move between machines by direct copy only. Logs show an ID and at most 80 characters of a response.
3. **Changes to a definition, a split or a judge go through the team** and are written in
   [DECISIONS.md](DECISIONS.md).
4. **Cost is estimated before any paid job, and spending is capped in code.** Every Tinker request passes a guard with a total budget, a reserve and a per-job cap (`configs/tinker_budget.yaml`). Real usage is logged, and a run stops itself when the budget is reached.
5. **AI assistance is logged** per session in [AI_USE.md](AI_USE.md).

---

## 11. Where to read more

| If you want | Read |
|---|---|
| The exact specification of every definition | [PROJECT_BRIEF.md](PROJECT_BRIEF.md), section 7 |
| The schedule, owners and poster layout | [PLAN.md](PLAN.md) |
| What each paper contributes and what to read before each step | [PAPERS.md](PAPERS.md) |
| The tables and figures the poster needs | [TABLES.md](TABLES.md) |
| Why something was done a particular way | [DECISIONS.md](DECISIONS.md) |
| The datasets and the per-model process in detail, with counts and examples | [DATA.md](DATA.md) |
| Whether the sample sizes are large enough, and what each number can support | [SAMPLE_SIZE.md](SAMPLE_SIZE.md) |
| What is done right now | [PROGRESS.md](PROGRESS.md) |
