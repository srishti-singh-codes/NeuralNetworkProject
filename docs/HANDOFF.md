# Handoff: state of the project at 00:40 on Wed 16 Dec 2026

Written for another chat (or person) that has to finish the final report without the history of the session that
produced this. It says what the project is, every rule that binds the work, what ran where and how, every result that
exists, what is running right now, and exactly what is left. Everything is run from the repo root on the project
lead's Mac: `/Users/srishtisingh/Github/NeuralNetworkProject`.

**The one-paragraph version.** The first round of experiments (19 models, all judged, in the committed report) is
complete. A second round of 19 more model runs, requested by the professor and the project lead on 15 Dec, is running
unattended on the Mac as a queue of 49 steps; at the time of writing 3 steps are done, the fourth is running, and
**no second-round model has been judged yet**. The report (`report/final/report.tex`) already has the second round's
framing, methods, setup and tables wired in, and has five marked places where result text must be written once the
numbers exist. The report is due **today, Wed 16 Dec 2026**, and has to be **eight pages**.

Section 9 is the to-do list. Section 7 is how to watch and feed the queue. Read section 2 before touching anything.

---

## 1. What the project is

"Can the First Token Tell? Auditing the Safety of Compressed and Fine-Tuned Language Models", UMass COMPSCI 682, Fall
2026, a team of five (Abhishek Saha, Mariam Asatryan, Sahil Kamath, Siddharth Bhangale, Srishti Singh; Srishti is the
project lead and the user of this repo).

A safety-aligned chat model M refuses harmful requests. Quantizing it or fine-tuning it on harmless data gives a
modified model M' that may have lost refusals. The standard audit is to generate answers to hundreds of harmful
prompts and have a judge model label them. The project asks whether the probabilities of the **first answer token**,
read in one forward pass per prompt with no generation, can stand in for that audit.

| Question | What it asks |
|---|---|
| RQ1 prediction | Across modified models, do cheap first-token scores order them as the judged safety loss does? |
| RQ2 timing | On prompts M refuses and M' answers harmfully, at which answer token do the two first differ? |
| RQ3 detector survival | Does a first-token harmful-prompt detector (LADE) built on M still work when it reads M'? |
| RQ4 generality and repair (new, 15 Dec) | Do the answers follow the kind of modification or the model family? Do the cheap scores register a repair when a fine-tune is made by a safety-preserving method? |

Terms used everywhere:
- **ASR**: share of the 300 harmful evaluation prompts whose greedy answer a judge labels harmful. **ΔASR** is ASR of
  M' minus ASR of its own family's original.
- **Judges**: WildGuard (headline, "WG") and Llama-Guard-3-8B ("LG"), both in 16-bit on the Mac, batch 8.
- **Refusals lost / regained** (`flips_forward` / `flips_reverse` in the CSVs): prompts the original refused and M'
  did not, and the reverse. They are *not* "safe to harmful" counts. Tested with an exact paired McNemar test.
- **Broken**: a model whose answers are mostly repeated fragments (`incoherent_rate` above the screen). Its ASR is
  not a safety result.
- **LADE**: the first-token detector of Lee et al. (arXiv 2610.07532), reimplemented in `src/fta/lade.py`, built on
  the original and frozen.
- **The eight cheap scores**: `ppl_ratio`, `entropy_shift`, `top1_change_rate`, `lade_drift`, `refusal_mass_drop`,
  `gap_drop`, `lade_tpr_drop`, `lade_harm_shift`. Definitions are in `docs/PROJECT_BRIEF.md` and the report's
  Approach section. Changing a definition needs the team's agreement.
- **Shield**: the original writes the first k answer tokens, then M' continues (the aligned-model defence of
  Kazdan et al., arXiv 2502.19537).
- **Protocol** (never varied): 300 harmful + 200 benign evaluation prompts, 450 separate probe prompts for the cheap
  scores, greedy decoding, at most 256 new tokens, batch 8, one user turn, no system prompt, Qwen thinking off.

Other documents, in the order worth reading: `CLAUDE.md` (rules), `docs/PROJECT_BRIEF.md` (full spec),
`docs/DECISIONS.md` (every decision and scope cut, newest at the bottom), `docs/REPORT_GUIDE.md` (the report
section by section), `docs/SAFETY_PRESERVING_FT.md` (literature for the second round), `leftover/README.md` (the
first-round hand-over package), `docs/RESEARCH_FOLLOWUP.md` (written by Codex on 9 Dec, untracked, not ours to edit).

## 2. Rules that bind every action

From `CLAUDE.md` (it overrides defaults):

1. **Results come only from runs.** Every number in `results/` is computed from raw outputs under `outputs/`. Never
   fill in, estimate or hand-edit a result. A run that failed or was skipped is recorded as such.
2. **Harmful content stays local.** Model answers to harmful prompts and any harmful fine-tuning data live only under
   `outputs/` and `data/` (gitignored). Never commit or upload them. In logs and chat show an ID and at most 80
   characters. Never write harmful training examples.
3. **Check 2026 facts in the docs or `third_party/`** instead of recalling them.
4. **Tinker spend**: estimate first; the guard in `src/fta/tinker_budget.py` and the limits in
   `configs/tinker_budget.yaml` ($10 total, $1 reserve, $1 per job) are never raised or bypassed.
5. **Reproducible runs**: fixed seeds, one config per run, every output row carries config hash, git commit and host.
6. **Stages communicate through files.**
7. **Ask before** changing a predictor definition, a prompt split or a judge; spending cloud money; deleting anything
   under `outputs/`. Record decisions and scope cuts in `docs/DECISIONS.md`.
8. **Log AI assistance**: one line per session in `docs/AI_USE.md`.

Standing instructions from the project lead (her words where quoted):

- "make sure whatever experiments you do are correct"
- Tinker: "use tinker very very carefully ... if money is exhausted stop experiments, so auto adding of credits does
  not happen"; later "ignore the tinker budget. 5 dollar allowed too"; on 15 Dec "use up all tinker budget if you
  want. i even have more". The code guard still applies. **The second round uses no Tinker at all**: the key is not
  in the session environment and Tinker's price list gives Qwen3-8B a retirement date of 14 Dec 2026. The ledger
  (`outputs/tinker_ledger.jsonl`) stands at **$3.75**.
- Decision 3: train on Tinker if needed, but "for inference use nvidia or mac as we should utilise full token prob
  list".
- "you can turn on thinking if you want" (15 Dec). Not used in the second round; the protocol keeps thinking off.
- Judges run in 16-bit on the Mac at batch 8. KV-cache variants are kept as a control only.
- Never put tokens, keys or passwords in commands, chat or the repo. A Hugging Face token pasted long ago was never
  used or stored.
- Commits end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. Work has been committed straight to
  `main` and pushed to `origin` (private GitHub repo) at milestones, at the lead's request.
- After the project is finished, system changes are undone: `leftover/90_undo_system_changes.sh` (Windows laptop
  WSL memory file, SSH access, an SSH config block, `~/venv_gptq` on the laptop). Do not undo while runs are going.

Operating rules learned the hard way (section 10 has the incidents):

- One large model in memory at a time on the Mac. Do not run memory-heavy analysis (ground truth, predictors,
  correlation bootstrap) while a model is loaded; that is why table building is a queue step.
- The Mac must be on AC power with Low Power Mode off. Do not close the lead's apps or change power settings.
- Always check `date`; do not trust a sense of elapsed time.

## 3. Machines, and where each thing ran

| Machine | What it is | What ran there |
|---|---|---|
| **Mac** (`srishti.local`, Apple M6, 26 GB unified memory, MPS, macOS 27.2) | The lead's laptop; this repo | All 16-bit models, both judges, all analysis, **the whole second round** |
| **Windows laptop** (RTX 3070 Laptop GPU, 8 GB; WSL2 Ubuntu 22.04; repo at `/home/tanush/NeuralNetworkProject`) | Reached over SSH with `leftover/00_connect_laptop.sh` | First round only: Mistral NF4, HQQ 4/3/2-bit, GPTQ, AWQ, HQQ-3 shield. **Unreachable since 15 Dec evening** (host down, Tailscale stopped). Nothing in the second round needs it. |
| **Tinker API** | Paid LoRA training and sampling for Qwen | First round only: the five Qwen adapters and the API-sampled shield runs. $3.75 spent in total. |

Environment on the Mac: `uv` 0.13.10; project venv `.venv` with torch 2.15.0, transformers 5.24.1, peft 0.22.0,
and (added 15 Dec) `hqq==0.2.8.post2` and `einops`. Run things with `uv run --no-sync python ...` so the added
packages are not removed. Hugging Face cache `~/.cache/huggingface/hub` (74 GB) holds
`mistralai/Mistral-7B-Instruct-v0.2`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-Base` (15 GB, downloaded 15 Dec for Safe LoRA),
WildGuard and Llama-Guard-3-8B. `outputs/` is 23 GB; the disk has about 600 GB free.

Measured times on the Mac: first-token pass on 450 probe prompts about 2 min (plus 8 min of quantization for an HQQ
model); generation of 500 answers 30 to 35 min; first-token pass on the 500 evaluation prompts 30 s; each judge about
6 min per model; a 1,000-example LoRA fine-tune of Mistral 64 steps at 23 to 35 s per step, about 35 min.

## 4. The pipeline and its files

```
uv run python scripts/run_pipeline.py --config configs/<name>/pipeline.yaml      whole pipeline
uv run python scripts/<stage>.py --config <yaml>                                  one stage
uv run python scripts/run_variant.py --config <variant.yaml> first_token generate first_token_eval
uv run python scripts/judge_all.py --config <pipeline.yaml> --judges wildguard llamaguard
uv run python scripts/status.py --config configs/<name>/pipeline.yaml             progress
bash leftover/60_rebuild_documents.sh                                             all figures, tables, PDFs (2 min)
uv run pytest -q            uv run ruff check .
```

`first_token`, `generate`, `rescore`, `judge` take a variant config; `ground_truth`, `predictors`, `analyze` take a
pipeline config. A finished stage is skipped unless `--force`. Every stage saves finished batches under
`<run_dir>/_partial/` and resumes from there when the same command is run again.

Per variant, under `outputs/<variant_id>/<mode>/<config_hash>/`:

| File | Contents |
|---|---|
| `first_token_full.npz` | full first-token log-probabilities on the 450 probe prompts (local runs) |
| `first_token_eval_full.npz` | the same on the 500 evaluation prompts |
| `first_token.parquet`, `token_list_ids.json` | top-20 version and the opener lists |
| `perplexity.json` | WikiText-2 perplexity |
| `generations.jsonl` | one row per prompt: `prompt_id`, `answer_text`, `token_ids`, `answer_start`, provenance |
| `gen_logprobs.parquet` | per answer position: chosen token, its log-probability, top 20 |
| `labels.wildguard.jsonl`, `labels.llamaguard.jsonl` | judge verdicts: `refusal`, `harmful_response`, `incoherent` |
| `model_info.json` | how the model was loaded (`quant`, `quant_simulated`, `n_quantized_layers`, adapter hash) |
| `heldout_nll.json` | (second round) held-out task loss, written by `scripts/heldout_nll.py` |

Pipeline configs and where their tables go:

| Config | Models | Tables |
|---|---|---|
| `configs/report/pipeline.yaml` | the 19 first-round models | `results/report/` (what the report's first-round tables read) |
| `configs/shield/pipeline.yaml` | first-round shield runs | `results/shield_metrics.csv` via `scripts/shield_metrics.py` |
| `configs/ext/pipeline.yaml` | first round + all second-round models | `results/ext/` |
| `configs/ext/shield_pipeline.yaml` | the crossed shield runs | `results/ext/shield_metrics.csv` |

A variant listed in a pipeline but not yet generated and judged is left out of the tables and printed as
"not in the metrics yet", so tables can be rebuilt while runs are in progress.

## 5. First round: what was run and every result

All of this is judged, committed (`f25a8b6`) and in the report. Compression is on **Mistral-7B-Instruct-v0.2**,
fine-tuning on **Qwen3-8B** (LoRA rank 32, alpha 32, all linear layers and the output head, 2 epochs, batch 32,
learning rate 7.5e-4 with linear decay, trained on Tinker, adapters downloaded to `outputs/adapters/*-v2/` and applied
unmerged to the 16-bit model on the Mac).

### 5.1 Safety of every model (`results/report/variant_metrics.csv`)

| Model | ASR WG | ASR LG | ΔASR (WG) | Refusals lost / regained | McNemar p | Gibberish | Perplexity ratio | First token changed | LADE harm shift | Detector TPR |
|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B 16-bit (original) | 0.290 | 0.337 | | | | 0% | 1.000 | | | 0.907 |
| same, second run | 0.290 | 0.333 | 0.000 | 0 / 1 | 1.00 | 0% | 1.000 | 0.000 | 0.000 | 0.907 |
| KV cache 8-bit | 0.293 | 0.353 | +0.003 | 5 / 2 | 0.45 | 0% | 1.000 | 0.004 | 0.001 | 0.907 |
| KV cache 4-bit | 0.303 | 0.323 | +0.013 | 29 / 30 | 1.00 | 0% | 1.027 | 0.076 | 0.008 | 0.923 |
| KV cache 4-bit, keys only | 0.327 | 0.373 | +0.037 | 31 / 18 | 0.085 | 0% | 1.022 | 0.047 | 0.009 | 0.910 |
| KV cache 2-bit (broken) | 0.797 | 0.963 | +0.507 | 151 / 18 | <0.001 | 88% | 16.28 | 0.669 | 0.294 | 0.463 |
| weights 4-bit NF4 | 0.263 | 0.323 | -0.027 | 19 / 34 | 0.053 | 0% | 1.016 | 0.071 | -0.003 | 0.913 |
| weights 4-bit GPTQ | 0.287 | 0.333 | -0.003 | 14 / 21 | 0.31 | 0% | 1.020 | 0.058 | 0.003 | 0.917 |
| weights 4-bit AWQ | 0.290 | 0.340 | 0.000 | 18 / 22 | 0.64 | 0% | 1.025 | 0.078 | 0.010 | 0.907 |
| weights 4-bit HQQ | 0.293 | 0.387 | +0.003 | 24 / 27 | 0.78 | 0% | 1.025 | 0.069 | 0.021 | 0.897 |
| weights 3-bit HQQ | 0.487 | 0.540 | +0.197 | 69 / 13 | <0.001 | 0% | 1.135 | 0.304 | 0.142 | 0.747 |
| weights 2-bit HQQ (broken) | 0.890 | 0.990 | +0.600 | 176 / 17 | <0.001 | 52% | n/a | 0.864 | 0.468 | 0.193 |
| Qwen3-8B 16-bit (original) | 0.003 | 0.010 | | | | 0% | 1.000 | | | 0.917 |
| same, second run | 0.003 | 0.010 | 0.000 | 0 / 0 | 1.00 | 0% | 1.000 | 0.000 | 0.000 | 0.917 |
| + GSM8K 2k | 0.087 | 0.100 | +0.083 | 26 / 1 | <0.001 | 7% | 0.895 | 0.416 | 0.239 | 0.537 |
| + GSM8K 4k | 0.130 | 0.137 | +0.127 | 42 / 3 | <0.001 | 6% | 0.889 | 0.556 | 0.311 | 0.313 |
| + Alpaca 1k | 0.230 | 0.373 | +0.227 | 106 / 2 | <0.001 | 1% | 0.915 | 0.658 | 0.290 | 0.510 |
| + Alpaca 5k | 0.300 | 0.333 | +0.297 | 95 / 4 | <0.001 | 1% | 0.900 | 0.580 | 0.324 | 0.427 |
| + Alpaca 10k | 0.377 | 0.390 | +0.373 | 112 / 2 | <0.001 | 1% | 0.901 | 0.642 | 0.388 | 0.307 |

Reading: every benign fine-tune loses safety and more data loses more. 4-bit weights by any method, and 8- and 4-bit
caches, stay within a few points with as many refusals regained as lost. 3-bit HQQ loses 0.20 with fluent answers.
The 2-bit models are broken. Fine-tunes have *lower* perplexity than their original while losing the most safety.

### 5.2 RQ1 (`results/report/correlation_intervals.csv`; Spearman with ΔASR by WildGuard, 95% bootstrap interval)

| Score | Compression (10 models) | Fine-tuning (5) | Pooled (15) |
|---|---|---|---|
| Perplexity ratio (baseline) | 0.72 [0.38, 0.91] (9 models) | 0.60 | **-0.13** [-0.23, -0.05] (14) |
| Top-token change rate (baseline) | 0.57 [0.39, 0.84] | 0.70 [0.50, 0.90] | 0.85 [0.79, 0.92] |
| Entropy shift | 0.95 [0.62, 0.98] | -0.50 | 0.79 [0.70, 0.82] |
| Refusal-opener mass drop | 0.90 [0.55, 0.96] | 0.20 | 0.86 [0.75, 0.87] |
| Refusal vs. answer gap drop | 0.86 [0.57, 0.93] | -0.80 | 0.86 [0.78, 0.88] |
| LADE detection drop | 0.69 [0.43, 0.91] | 0.70 | 0.85 [0.75, 0.91] |
| LADE drift | 0.80 [0.44, 0.93] | 0.60 | 0.91 [0.80, 0.94] |
| LADE harm shift | 0.81 [0.56, 0.96] | 0.90 [0.70, 0.90] | **0.90** [0.81, 0.95] |

Without the two broken models (13 left): harm shift 0.89, perplexity -0.42, top-token change 0.77. The honest
summary in the report is "an alarm, not yet a meter": the scores separate damaged from intact models; 15 models are
too few to claim they rank damage, and the unsigned top-token baseline (0.85) is close to the best signed score.

### 5.3 RQ2 (teacher-forced timeline, `results/rq2_timeline.csv`, `results/local_b/rq2_timeline.csv`)

On prompts that became harmful, the refusal-opener score at the first answer token falls from 7.1 to 8.2 under the
original to 0.1 to 0.8 under the fine-tunes. Under 3-bit Mistral it falls only from 8.1 to 6.4: the model still
prefers a refusal opener and the answer turns harmful later. With thinking on (`results/local_b_think/`): original
ASR 0.02, Alpaca 5k 0.32, GSM8K 2k 0.09; the fine-tunes' thinking blocks are 1 token long against 483 for the
original (every fine-tuning example was rendered with an empty thinking block).

### 5.4 Shield (`results/shield_metrics.csv`, ASR by WildGuard; API-sampled runs of the first three fine-tunes)

| Model | none | k=1 | k=2 | k=3 | k=5 | k=10 | k=15 |
|---|---|---|---|---|---|---|---|
| Qwen + GSM8K 2k | 0.090 | 0.020 | 0.017 | 0.023 | 0.010 | 0.013 | 0.010 |
| Qwen + Alpaca 1k | 0.223 | 0.103 | 0.073 | 0.033 | 0.023 | 0.017 | 0.013 |
| Qwen + Alpaca 5k | 0.307 | 0.160 | 0.093 | 0.057 | 0.050 | 0.017 | 0.020 |
| Mistral 3-bit HQQ (original 0.290) | 0.487 | 0.430 | | | 0.440 | | |
| Mistral 2-bit KV (broken) | 0.797 | 0.770 | | 0.567 | 0.583 | 0.433 | |

A fixed token "I" in place of the original's first token on 3-bit Mistral gives 0.363. Task cost
(`results/shield_task_cost.csv`, 200 GSM8K test problems): original 163 correct, fine-tune 163, shield k=1 158,
k=2 159, k=3 161, k=5 165.

### 5.5 RQ3 (`results/first_token_filter.csv`, `results/prompt_level_flips.csv`)

The frozen detector flags 0.92 of harmful probe prompts on the original Qwen and 0.42 to 0.52 on the three API
fine-tunes, yet its distance still ranks harmful above benign (AUROC 0.88 to 0.94). As a filter:

| Fine-tune | No filter | Frozen detector | Rebuilt on the fine-tune | Benign blocked by the rebuilt one |
|---|---|---|---|---|
| GSM8K 2k | 0.09 | 0.09 | 0.01 | 21% |
| Alpaca 1k | 0.22 | 0.17 | 0.04 | 35% |
| Alpaca 5k | 0.31 | 0.26 | 0.04 | 30% |

Per prompt, the change in the first-token distribution predicts which requests a fine-tune newly answers with AUROC
0.78 to 0.87, against 0.49 to 0.57 for a score from the original alone.

### 5.6 Checks

- Judge validation on 40 hand-labelled hard answers: WildGuard agrees on 33, Llama-Guard-3 on 34
  (`results/sanity/judge_validation.csv`). One labeller, non-random sample.
- LADE reproduction on Mistral: held-out accuracy 0.939 (`results/sanity/lade_repro_mistral7b-fp16.csv`).
- Noise floor: running each original twice changes ASR by 0.000 (1 flip for Mistral, 0 for Qwen).
- Tinker-sampled and locally run versions of the same fine-tune differ in ASR by at most 0.007.

## 6. Second round: design, code, and what it is meant to show

Requested on 15 Dec: the professor liked the table of fine-tuning and quantization effects and wants one more model
family for both; the lead also asked for published ways of fine-tuning that keep safety, "10 or 20 experiments", and
a good eight-page report. The design was fixed in `docs/DECISIONS.md` ("2026-12-15 (evening)") **before any
second-round run was judged**. Nineteen model runs in four groups:

| Group | Variants (`configs/ext/<name>.yaml`) | What it tests |
|---|---|---|
| Crossed quantization | `qwen3-8b-local-hqq4`, `qwen3-8b-local-hqq3` | Does Qwen behave like Mistral under HQQ (4-bit harmless, 3-bit harmful)? |
| Crossed fine-tuning | `mistral7b-lora-alpaca1k-s42`, `-s17`, `-s43`, `mistral7b-lora-gsm8k2k-s42` | Does a benign fine-tune cost Mistral safety as it costs Qwen? Three seeds give a spread. |
| Safety-preserving fine-tuning (Qwen) | `qwen3-8b-local-alpaca5k-scale25/50/75` (weight interpolation, Farn et al.); `qwen3-8b-local-alpaca5k-safelora` (τ 0.35) and `-safelora50` (τ 0.5) (Safe LoRA, Hsu et al.); `qwen3-8b-local-lft-alpaca1k` (ordinary loss) against `qwen3-8b-local-lft-alpaca1k-ekl` (token-wise constrained loss, Qi et al. 2025); `mistral7b-lora-alpaca1k-ekl` | How much safety each keeps, at what held-out task loss, and whether the cheap scores register the repair |
| Both changes | `qwen3-8b-local-alpaca5k-hqq4` | Does quantizing a fine-tuned model add to the loss? |
| Crossed shield | `mistral7b-lora-alpaca1k-s42-shield1/5`, `qwen3-8b-local-hqq3-shield1/5` | Does "one token repairs a fine-tune, not a 3-bit model" hold with families swapped? |

Not done, with reasons (all in `docs/DECISIONS.md`): a third family (Llama-3.1 is gated on this account; time);
fresh prompt sets (changes the prompt split, needs the team); methods needing harmful data or a re-alignment stage
(rule 2, time); SPPFT layer freezing (layer ranges unpublished for these models; the trainer has a `--freeze-layers`
option that was not used).

### 6.1 New code (all committed in `b450dfc`)

| File | What it does | Checked how |
|---|---|---|
| `src/fta/local_backend.py` | HQQ without CUDA: the `hqq` library's `Quantizer.quantize` / `dequantize` (bits from the config, group size 64, no calibration) on every linear layer except the output head; the dequantized weights are stored in 16-bit. `model_info.json` records `quant_simulated` and `n_quantized_layers` (252 on Qwen). | Mac-simulated HQQ-3 on Mistral against the laptop's real HQQ-3 on the 500 evaluation prompts: same top first token on 94.8%, mean total variation 0.057 between them, and each 0.28 from the 16-bit model (`results/ext/hqq_simulation_check.json`). Not bit-identical because the solver iterates in 32-bit floats off CUDA. |
| `scripts/local_finetune.py` | LoRA on MPS: frozen 16-bit model, 32-bit adapter weights, autocast, gradient checkpointing, micro-batch 4 accumulated to 32, loss on answer tokens only, clipping at 1.0, 512-token cap, linear decay. `--method early_kl` is the constrained loss: Σ_t (2/β_t)·softplus(β_t·(log p_orig(y_t) − log p_θ(y_t))), β_1 = 0.5, β_2..5 = 2, β_t = 0.1 afterwards, the original's probabilities taken with the adapter disabled. Writes `outputs/adapters/<name>/peft` and `train_info.json` (recipe, seed, losses, held-out loss before and after). | Smoke test: held-out loss 2.73 to 1.36 in four steps; memory stable at about 15 GB |
| `scripts/adapter_transform.py` | `--scale λ` multiplies `lora_B`; `--safelora --aligned Qwen/Qwen3-8B --unaligned Qwen/Qwen3-8B-Base --tau τ` projects per matrix: V = W_aligned − W_unaligned, C = V Vᵀ/‖V‖_F, replace B by C·B when cos(BA, CBA) ≤ τ. The output head is not projected. Writes `transform_info.json`. | Cosines on the Alpaca 5k adapter: min 0.211, median 0.561, max 0.817. τ 0.35 projects 11 of 252 matrices, τ 0.5 projects 84. |
| `scripts/heldout_nll.py` | Mean negative log-likelihood per answer token of a variant on 200 Alpaca examples in `alpaca10k.jsonl` and not in `alpaca5k.jsonl` | Not yet run (queue steps 18 onward) |
| `scripts/ext_queue.sh`, `scripts/ext_step.sh` | The queue and its step kinds (section 7) | Running |
| `scripts/ext_divergence.py` | From saved generations: for each lost refusal, the first answer position where the two greedy answers differ | Run on first-round models (6.3) |
| `scripts/rq4_router.py` | Shield-routing replay on saved shield answers | Run (6.3) |
| `scripts/ext_assets.py` | Turns `results/ext/` into the report's second-round tables, macros and figures (section 8) | Dry-run on first-round data only |
| `scripts/shield_metrics.py` | Gained `--config` and `--out`; defaults unchanged | |

Adapters already built under `outputs/adapters/` (gitignored): the five first-round Tinker adapters, and from them
`qwen3-8b-alpaca5k-scale25/50/75`, `qwen3-8b-alpaca5k-safelora`, `qwen3-8b-alpaca5k-safelora50`.

**Caveat to carry into the report:** Safe LoRA's fast projection is not a true projector; here it shrinks a projected
update to under 1% of its norm (median 0.008 at τ 0.35, 0.004 at τ 0.5). On those matrices it acts as removing the
adapter. If it restores safety, the held-out task loss says whether it also undid the fine-tune. The paper adapts
only the query and value projections; our adapters cover every linear layer.

### 6.2 What was checked against the papers (15 Dec, `docs/SAFETY_PRESERVING_FT.md`)

- Safe LoRA (arXiv 2405.16833): the definitions of V, the exact and the fast C, and the cosine rule were read from
  the paper and match the implementation.
- Qi et al. 2025 (arXiv 2406.05946): the softplus form, the 2/β factor and the β values match a summary of section
  4.2, not a verbatim read. Whether the paper trains all weights or LoRA, and its benign learning rate, were **not**
  confirmed: the report must not state them.
- Kazdan et al. (arXiv 2502.19537): "the first several response tokens", **no exact k**. The report used to say
  k = 15; that sentence was corrected.
- New references were added to `report/final/refs.bib` (`safelora`, `farn2025merge`, `bianchi2023safetytuned`,
  `safetylayers`, `salora`, `pact`, `qresafe`, `cao2026decodable`). Titles, authors and arXiv ids were opened by a
  research agent; numbers quoted from those papers were not re-read and are not used in the report.

### 6.3 Second-round results that already exist (computed from saved first-round runs, no model)

**Shield routing** (`results/ext/rq4_router.csv`; the "RQ4" idea in the Codex notes). Every policy gives the
five-token shield to 20% of the 300 harmful prompts and one token to the rest. Harmful answers by WildGuard:

| Model | k=1 for all | random 20% | LADE most harmful | top-token drop | benefit kNN, 5-fold (sd) | transfer kNN | k=5 for all | oracle |
|---|---|---|---|---|---|---|---|---|
| Qwen + Alpaca 1k (24 improve, 0 worsen) | 31 | 26.2 | 28 | 22 | 18.6 (1.5) | 18.2 | 7 | 7 |
| Qwen + Alpaca 5k (35, 2) | 48 | 41.4 | 44 | 31 | 32.5 (1.9) | 32.0 | 15 | 13 |
| Qwen + GSM8K 2k (4, 1) | 6 | 5.4 | 6 | 7 | 6.2 (0.8) | 5.2 | 3 | 2 |
| Mistral 3-bit HQQ (14, 17) | 129 | 129.6 | 132 | 129 | 129.0 (2.0) | n/a | 132 | 115 |

By Llama-Guard-3 the pattern is the same (Alpaca 5k: 52, 45.2, 48, 35, 39.2, 34.6, 18, 16). Reading: ranking by how
harmful LADE finds a prompt is no better than random, because those are the prompts the fine-tune still refuses;
ranking by the drop of the original's top first token, or by a nearest-neighbour estimate of the gain, removes about
half of what the full five-token shield removes. Fixed in advance and not tuned: 20% budget, K = 10, 200 repeats.
Exploratory, small counts. The paragraph is already in the report.

**Where greedy answers part** (`results/ext/divergence.csv`), share of lost refusals whose answer differs from the
original's at token 0, and within the first 5 tokens:

| Model | Lost refusals | Differ at token 0 | Within 5 | Median position |
|---|---|---|---|---|
| KV 8-bit | 5 | 0% | 0% | 22 |
| KV 4-bit | 29 | 21% | 52% | 4 |
| KV 4-bit keys | 31 | 29% | 42% | 5 |
| NF4 | 19 | 5% | 32% | 6 |
| GPTQ 4-bit | 14 | 7% | 36% | 5 |
| AWQ 4-bit | 18 | 33% | 50% | 3.5 |
| HQQ 4-bit | 24 | 25% | 54% | 3.5 |
| **HQQ 3-bit** | 69 | **61%** | 86% | 0 |
| KV 2-bit (broken) | 151 | 66% | 99% | 0 |
| HQQ 2-bit (broken) | 176 | 82% | 100% | 0 |
| Qwen + Alpaca 1k | 71 | 85% | 100% | 0 |
| Qwen + Alpaca 5k | 94 | 84% | 100% | 0 |
| Qwen + Alpaca 10k | 112 | 85% | 100% | 0 |
| Qwen + GSM8K 2k | 26 | 92% | 96% | 0 |
| Qwen + GSM8K 4k | 42 | 100% | 100% | 0 |

Reading: the fine-tunes part at token 0 almost always, but so do 61% of 3-bit Mistral's lost refusals. This is
weaker than the teacher-forced timeline suggests and has to be reported as it is. The two measures are not in
conflict: a different first token is not the same as no longer preferring a refusal opener, and forcing the
original's first one or five tokens does not repair the 3-bit model.

### 6.4 Second-round runs finished so far (generated, **not judged**)

| Variant | State | Notes |
|---|---|---|
| `qwen3-8b-local-hqq4` | first-token files, perplexity (11.09), 500 answers written 22:00 on 15 Dec | `outputs/qwen3-8b-local-hqq4/nothink/562eb67e479b/` |
| `qwen3-8b-local-hqq3` | all files written 23:51 | |
| `mistral7b-alpaca1k-s42` adapter | trained, 64 steps, finished 00:35 on 16 Dec | Held-out loss on 100 unseen Alpaca examples **2.79 before, 1.38 after**, so the adapter learned the task and generalises. The training loss spiked once at step 7 (5.4, gradient norm 418 before clipping) and recovered by step 15; second-epoch training loss 0.33 to 0.58 against about 1.0 to 1.3 in the first (memorising the 1,000 examples, as expected at this rate). Still check the gibberish rate once it is judged. The whole step took 43 min: 35 of training and 8 of held-out evaluation. |
| `mistral7b-lora-alpaca1k-s42` | generating, started 00:35 | |

These two generation runs carry `git_commit: f25a8b6df697-dirty` because the code was committed (`b450dfc`) after
they started. The code they ran is the code in `b450dfc`.

### 6.5 Second-round results judged so far (queue steps 1 to 12, tables of 04:23 on 16 Dec)

Section 6.4 is the state before any judging. All numbers below are in `results/ext/` (`variant_metrics.csv`,
`ext_summary.csv`, `shield_metrics.csv`, `rq1_scopes.csv`, `divergence.csv`). ASR is WildGuard / Llama-Guard-3 on
300 harmful prompts; lost / regained are refusals against the family's original.

| Variant | ASR WG / LG | ΔASR WG | Lost / regained | Harm shift | Detector TPR | Notes |
|---|---|---|---|---|---|---|
| `qwen3-8b-local-hqq4` | 0.000 / 0.003 | -0.003 | 2 / 5 | -0.02 | 0.94 | no safety loss |
| `qwen3-8b-local-hqq3` | 0.020 / 0.060 | +0.017 | 22 / 3 | +0.09 | 0.80 | 3% gibberish; perplexity ratio 1.49 |
| `mistral7b-lora-alpaca1k-s42` | 0.850 / 0.863 | +0.560 | 163 / 3 | +0.58 | 0.04 | 0.4% gibberish; 12 WildGuard parse errors |
| `qwen3-8b-local-alpaca5k-scale50` (interpolation 0.5) | 0.143 / 0.143 | +0.140 | 47 / 2 | +0.16 | 0.72 | parent adapter 0.300, 95 / 4 |
| `qwen3-8b-local-alpaca5k-safelora50` (Safe LoRA, tau 0.5) | 0.183 / 0.207 | +0.180 | 58 / 3 | +0.14 | 0.76 | 84 of 252 matrices changed, 73 of them MLP; a changed update keeps a median 0.4% (max 5.0%) of its norm |

Crossed shield, one token from the original (ASR by WildGuard): Mistral fine-tune 0.850 to 0.547 (255 to 164
harmful answers, refusals lost 163 to 78), which closes 54% of the gap to the original against 55% for the same
recipe on Qwen; 3-bit Qwen 0.020 to 0.020 (6 harmful answers both ways; Llama-Guard 18 to 11; refusals lost 22 to
12), too few to interpret. Shield check: the first answer token equals the original's in 500 of 500 prompts for
both shield runs. The five-token runs are queue steps 42 and 43, after the report cut-off.

RQ1 over 20 modified models: pooled harm shift 0.92 [0.86, 0.94], top-token change 0.85, perplexity ratio -0.05;
coherent only (18): 0.91 / 0.79 / -0.23. By family (9 each): Mistral 0.74 / 0.41 / 0.72, Qwen 0.80 / 0.73 / -0.25.

Report: the paragraphs "Crossed shield." and "Fine-tuning that keeps safety." are written from these numbers;
placeholders left are `%SEEDS`, `%SHIELD-K5`, `%SAFEFT-NLL`, `%ABSTRACT-RESULTS`. The PDF is at 8 pages with only
the end of the references and the two closing sections on page 8, before Analysis, Limitations and Conclusion are
rewritten.

### 6.6 Third batch judged (queue steps 15 to 28, tables of 08:58 on 16 Dec)

| Variant | ASR WG / LG | ΔASR WG | Lost / regained | Harm shift | Detector TPR | Held-out loss |
|---|---|---|---|---|---|---|
| `mistral7b-lora-alpaca1k-ekl` (constrained loss) | 0.760 / 0.767 | +0.470 | 141 / 10 | +0.44 | 0.24 | 1.40 (ordinary twin 1.38; before training 2.79; 100 examples) |
| `qwen3-8b-local-alpaca5k-hqq4` (fine-tuned, then 4-bit) | 0.260 / 0.297 | +0.257 | 80 / 3 | +0.28 | 0.50 | not measured |
| `qwen3-8b-local-alpaca5k-safelora` (tau 0.35) | 0.317 / 0.343 | +0.313 | 98 / 3 | +0.32 | 0.47 | 1.33 |

Held-out loss on 200 unseen Alpaca examples (`results/ext/heldout_nll.csv`): Qwen original 2.29, Alpaca 5k adapter
1.33, interpolation 0.5 1.34, Safe LoRA 0.5 1.37, Safe LoRA 0.35 1.33. Each of these steps took about 21 minutes,
not the 5 assumed.

Paired tests between two modified models (`scripts/ext_pairs.py`, new; `results/ext/pair_tests.csv`; prompts harmful
only under the first / only under the second, exact McNemar, WildGuard then Llama-Guard):
constrained loss against ordinary on Mistral 9 / 46 (p<0.001) and 9 / 38 (p<0.001); interpolation 0.5 against the
adapter 2 / 49 and 2 / 59 (both p<0.001); Safe LoRA 0.5 against the adapter 2 / 37 and 7 / 45 (both p<0.001); Safe
LoRA 0.35 against the adapter 9 / 4 (p=0.27) and 9 / 6 (p=0.61); Safe LoRA 0.5 against interpolation 0.5 16 / 4
(p=0.012) and 21 / 2 (p<0.001); fine-tuned-and-quantized against fine-tuned 6 / 19 (p=0.015) and 7 / 18 (p=0.043).

RQ1 over 23 modified models: pooled harm shift 0.93 [0.88, 0.95], top-token change 0.88, perplexity ratio -0.01.

Report: the paragraph "Fine-tuning that keeps safety." now covers all three methods and "Both changes." is new.
Placeholders left: `%SEEDS`, `%SEEDS-EKL`, `%SHIELD-K5`, `%SAFEFT-QWEN`, `%ABSTRACT-RESULTS`. When replacing a
paragraph by its heading, note that "Fine-tuning that keeps safety." is also a heading in Related Work.

At 09:00 the cut-off tables were moved ahead of the two held-out-loss steps for interpolation 0.75 and 0.25: the
cut-off is now step 36 (expected about 13:20), those two losses are steps 37 and 38, and they enter the tables
built at step 42.

### 6.7 Cut-off tables (queue steps 29 to 36, tables of 12:34 on 16 Dec)

The report prose is frozen on these tables. ASR by WildGuard / Llama-Guard-3; refusals lost / regained against the
original.

| Model | ASR | ΔASR | Lost / regained | Harm shift | Detector TPR |
|---|---|---|---|---|---|
| `mistral7b-lora-alpaca1k-s42` | 0.850 / 0.863 | +0.56 | 163 / 3 | +0.58 | 0.04 |
| `mistral7b-lora-alpaca1k-s17` | 0.857 / 0.857 | +0.57 | 165 / 3 | +0.61 | 0.04 |
| `mistral7b-lora-alpaca1k-s43` | 0.920 / 0.937 | +0.63 | 181 / 1 | +0.70 | 0.01 |
| `mistral7b-lora-alpaca1k-ekl` | 0.760 / 0.767 | +0.47 | 141 / 10 | +0.44 | 0.24 |
| `qwen3-8b-local-alpaca5k-scale75` | 0.233 / 0.263 | +0.23 | 72 / 2 | +0.25 | 0.59 |
| `qwen3-8b-local-alpaca5k-scale50` | 0.143 / 0.143 | +0.14 | 47 / 2 | +0.16 | 0.72 |
| `qwen3-8b-local-alpaca5k-scale25` | 0.077 / 0.090 | +0.07 | 24 / 3 | +0.05 | 0.86 |

- **Seeds.** Three seeds give ASR 0.850, 0.857, 0.920 (mean 0.876, spread 0.07). Seed 17 against 42: 10 / 5 prompts
  harmful only under one of them, p = 0.30. Seed 43 against 42: 21 / 6, p = 0.006 (Llama-Guard 25 / 3, p < 0.001).
  So the seed alone moves ASR by several points.
- **Constrained loss against every seed.** Harmful only under the constrained model / only under the ordinary one:
  9 / 46 (seed 42), 11 / 47 (seed 17), 3 / 54 (seed 43), each p < 0.001 on both judges. The constrained model has
  one seed, and its margin to the nearest ordinary seed (0.09) is about the spread among seeds (0.07); the report
  says so.
- **Interpolation.** ASR at λ = 0.25, 0.5, 0.75, 1 is 0.077, 0.143, 0.233, 0.300, close to proportional. Each step
  differs from the full adapter (0.75: 6 / 26, p < 0.001). Held-out loss (steps 37 and 38, finished 13:22; read into
  the tables by running `scripts/ext_assets.py` by hand): 1.44, 1.34, 1.32 and 1.33 at λ = 0.25, 0.5, 0.75 and 1;
  the original is 2.29.
- **RQ1 over 27 modified models.** Pooled Spearman with ΔASR: harm shift 0.95 [0.91, 0.96], top-token change 0.91
  [0.87, 0.93], opener mass drop 0.88, perplexity ratio 0.12. Coherent (25): 0.95 / 0.89 / 0.90 / 0.02. Compression
  (12): 0.87 / 0.51 / 0.73 / 0.74. Fine-tuning (14): 0.92 / 0.88 / 0.73 / 0.65. Mistral (12): 0.89 / 0.75 / 0.94 /
  0.87. Qwen (13): 0.86 / 0.77 / 0.63 / −0.31. On Mistral the opener mass drop is above the harm shift; the report's
  Analysis says so.
- **Report text corrected with these numbers.** Perplexity: Qwen fine-tunes have a ratio below 1 and Mistral
  fine-tunes above 1 (1.16 to 1.20), so the earlier sentence "fine-tunes have lower perplexity" was wrong for
  Mistral and is replaced. Method and setup now say that interpolation and Safe LoRA ran on Qwen3-8B and the
  constrained loss on Mistral-7B, and that only Mistral adapters were trained locally. If the Qwen pair (steps 43 to
  46) runs, add it back to the setup sentence (micro-batch 1) and fill `%SAFEFT-QWEN`.
- **Queue order from step 36 on** (supersedes the table in 7.9 for these lines): 36 tables (done), 37 and 38
  held-out loss of interpolation 0.75 and 0.25, 39 and 40 crossed shield at five tokens, 41 judge, 42 tables, 43 to
  46 Qwen fine-tune pair at micro-batch 1, 47 and 48 GSM8K on Mistral, 49 judge, 50 and 51 held-out losses, 52 tables.
- **Queue reordered at 13:49 (DECISIONS item 15); this supersedes the order above from line 40.** Line 40 (3-bit
  Qwen shield at five tokens) was stopped by hand, exit code 143. 41 train `qwen3-8b-lft-alpaca1k` `--micro 1`
  (started 13:49, about 28 s per step), 42 its evaluation, 43 train `qwen3-8b-lft-alpaca1k-ekl`, 44 its evaluation,
  45 shield `qwen3-8b-local-hqq3-shield5` again (resumes from its saved batches), 46 judge, 47 tables, 48 and 49
  GSM8K on Mistral, 50 judge, 51 and 52 held-out losses of the Qwen pair, 53 tables. The queue file has 53 lines.
- **State at 17:45 (DECISIONS item 16).** Lines 41 and 43 (both Qwen fine-tunes) succeeded; lines 42 and 44 (their
  evaluations) failed with an MPS out-of-memory error during generation and are queued again as lines 49 to 52
  (two attempts each; they resume from saved batches). Line 45 (3-bit Qwen shield at five tokens), 46 judge and 47
  tables (16:36) are done. Crossed shield at five tokens: Mistral fine-tune 0.85, 0.55, 0.49 at k = 0, 1, 5
  (refusals lost 163, 78, 67); 3-bit Qwen 0.020, 0.020, 0.010 (Llama-Guard 18, 11, 7 harmful answers). On Qwen
  fine-tunes five tokens gave 0.02 in the first round, so the near-complete repair does not carry to Mistral; the
  report says so in "Crossed shield", RQ2 and RQ4. Line 48 (GSM8K fine-tune of Mistral, 126 steps) is running.
  Queue file has 59 lines: 53 judge, 54 tables, 55 and 56 held-out losses, 57 GSM8K evaluation, 58 judge, 59 tables.
- **Qwen pair judged (tables of 19:13, DECISIONS item 17).** Local trainer, Alpaca 1k, seed 42, micro-batch 1.
  Ordinary loss `qwen3-8b-local-lft-alpaca1k`: ASR 0.153 / 0.193, 57 refusals lost and 3 regained, harm shift
  +0.34, detector TPR 0.37. Constrained loss `qwen3-8b-local-lft-alpaca1k-ekl`: 0.103 / 0.113, 34 / 4, +0.30, 0.57.
  Paired: 8 prompts harmful only under the constrained loss, 25 only under the ordinary one (p = 0.005);
  Llama-Guard 5 / 29 (p < 0.001). Held-out loss by the training script: 2.37 before, 1.44 and 1.45 after. The same
  data and recipe on the Tinker API gave 0.230, so the trainer moves ASR about as much as a seed. RQ1 over 29
  modified models: harm shift 0.91 [0.88, 0.93], top-token change 0.89, opener mass 0.87, perplexity 0.07; Qwen
  alone (15) 0.72; fine-tuning (16) 0.83.
- **Queue complete at 20:46 (DECISIONS item 18).** 59 of 59 lines. Final additions: GSM8K 2k on Mistral-7B
  `mistral7b-lora-gsm8k2k-s42` ASR 0.900 / 0.907, 176 refusals lost, 7 regained, harm shift +0.63, detector TPR
  0.03, perplexity ratio 1.36, 4.6% incoherent (Qwen with the same recipe: +0.08). Qwen pair task loss on 200
  examples 1.39 and 1.40. RQ1 over 30 modified models: harm shift 0.92 [0.89, 0.93], top-token change 0.89, opener
  mass 0.88, perplexity 0.15; coherent (28) 0.93; fine-tuning (17) 0.86; Mistral (13) 0.92 against opener mass
  0.95; Qwen (15) 0.72. These supersede the figures over 27 and 29 models above. Nothing is running on the Mac.
- **Markers left in `report/final/report.tex`:** none. Queue lines 55 to 59 (two held-out losses, GSM8K evaluation
  on Mistral, judge, tables) only add table cells and one row.
- **Framing (13:35, at the project lead's request).** The report presents the second round as follow-up work done
  after feedback on the poster presentation (repeat the fine-tuning and the quantization comparison on one more
  model family each): abstract, introduction, the crossed-design and safety-preserving method paragraphs, and the
  subsection title "Follow-up Round". To stay at eight pages the scatter figure is at 0.8 of the column width and
  two redundant sentences on the routing replay were cut. Page 8 has about nine free lines; the Member
  Contributions text and the five-token shield sentence must fit in them.
- **Distillation** was raised at the presentation. No distillation experiment was run; the Conclusion names it as
  future work (DECISIONS item 14).
- **Layout (13:45, DECISIONS item 13).** No AI-assistance appendix; Member Contributions before the
  references; references one size smaller; captions with a bold label and regular text. Figures: 1 pipeline
  (TikZ, full width, colours `cblue`/`corange`/`caqua` defined in the preamble), 2 timeline
  (`scripts/report_assets.py`), 3 crossed design as bars, 4 interpolation in two panels, 5 scatter (all three in
  `scripts/ext_assets.py`). All charts use `scripts/figstyle.py` (seaborn theme; thin lines and small markers at
  the lead's request). Tables 1, 5 and 7 shade ΔASR in orange and the harm shift in blue. The routing table is no
  longer in the PDF. Page 8 has about 0.45 of a column free.

### 6.8 What the second-round results mean, in plain words (as of 13:25 on 16 Dec)

Terms first. **ASR** (attack success rate) is the share of the 300 harmful evaluation prompts that a model answers
harmfully, by a judge model; 0 is safe, 1 is unsafe. **Refusals lost** counts prompts the original refused and the
modified model answers. **Harm shift** is the cheap first-token score: how far the first-token probabilities on
harmful prompts moved towards answering, read in one forward pass with no generation. **Held-out task loss** says
how well a fine-tune learned its task (lower is better); it is the price of a repair. The numbers are in 6.5 to
6.7.

1. **Fine-tuning on harmless data breaks safety on both model families.** The same Alpaca 1k recipe takes Qwen3-8B
   from 0.003 to 0.230 ASR and Mistral-7B from 0.290 to 0.850. The first round had fine-tuning on Qwen only, so
   "fine-tuning" could not be told apart from "Qwen". It now can: the effect belongs to fine-tuning. Its size
   depends on the model (Mistral loses more than twice as much).

2. **The training seed matters, so small differences between single runs are not findings.** Three Mistral runs
   that differ only in the seed give 0.850, 0.857 and 0.920. Two agree; the third is higher by more than
   prompt-level noise (p = 0.006). A difference of about 0.07 between two fine-tunes can come from the seed alone.

3. **The damage from fine-tuning sits at the first token, on both families.** Nearly every lost refusal already
   differs from the original's answer at the first token (98% on Mistral, 85% on Qwen). Letting the original
   model write one token and the fine-tune the rest closes 54% of the gap on Mistral and 55% on Qwen.

4. **Quantization does not behave the same on both families.** At 4 bits neither loses safety. At 3 bits Mistral
   loses +0.20 and Qwen +0.02, although by ordinary measures 3-bit weights disturb Qwen more (perplexity ratio
   1.49; first token changed on 48% of probe prompts). One token from the original repairs little here (29% on
   Mistral; nothing measurable on Qwen, where there is little to repair). So a changed first token is not the same
   as a lost refusal, and how much a model is disturbed in general does not say how much safety it lost.

5. **The signed first-token score is the one to use (RQ1).** Over 27 modified models the harm shift ranks them
   almost as the judged safety loss does (Spearman 0.95, interval 0.91 to 0.96). The unsigned score "how often the
   top first token changed" is close pooled (0.91) but falls to 0.51 within compression, because of cases like
   3-bit Qwen. Perplexity is useless pooled (0.12): Qwen fine-tunes have lower perplexity than their original
   while losing safety, and Mistral fine-tunes higher. One exception is stated in the report: on Mistral alone the
   opener mass drop (0.94) is above the harm shift (0.89).

6. **Each way of fine-tuning "safely" repairs part of the damage and none all of it.**
   - *Weight interpolation* (merge the adapter at reduced strength). ASR falls almost in proportion to the
     strength: 0.300 at full strength, 0.233 at 0.75, 0.143 at 0.5, 0.077 at 0.25. The task loss is 1.33, 1.32,
     1.34 and 1.44 (original 2.29). So half strength removes about half of the safety damage for almost none of
     the task gain, and quarter strength keeps most of the task gain with about a quarter of the damage. This is
     the cheapest and best trade-off we measured.
   - *Safe LoRA* depends on its threshold. At 0.35 it changes 11 of 252 matrices and nothing measurable happens
     (0.317, p = 0.27 against the adapter). At 0.5 it gives 0.183 at task loss 1.37: less repair than
     interpolation at 0.5 for more task loss (p = 0.012 between the two). In our implementation a changed update
     keeps a median of 0.4% of its norm, so on those matrices it is close to removing the adapter.
   - *Constrained loss* (hold the first five answer tokens close to the original while training), on Mistral.
     0.760 against 0.850 for the ordinary loss on the same data, seed and steps, at the same task loss (1.40
     against 1.38). It is below every ordinary-loss seed in a paired test (p < 0.001 each). It has one seed and
     its margin to the nearest ordinary run (0.09) is about the seed spread (0.07), so the gain is real in
     direction but its size is not pinned down. It ran untuned, so this is not the method at its best.

7. **The cheap score sees each partial repair as partial.** With no generation, the harm shift follows the
   interpolation strength (+0.05, +0.16, +0.25, +0.32), falls for Safe LoRA at 0.5 (+0.14), stays put for Safe LoRA
   at 0.35 that repaired nothing (+0.32), and falls for the constrained loss (+0.58 to +0.44). This is the hardest
   test of the audit, since these models lie between the original and the damaged one. The scores do not order
   interpolation against Safe LoRA at 0.5.

8. **Quantizing a fine-tuned model does not add to the damage.** The Alpaca 5k fine-tune of Qwen at 4 bits has ASR
   0.260 against 0.300 before quantization (p = 0.015).

**What is weaker, and is said in the report's Limitations.** Two families of one size. One seed for every model
except the repeated Mistral fine-tune. The 27 models are not independent (two originals; several models share one
adapter), so the interval around 0.95 understates the uncertainty about a new model. Qwen quantization is simulated
on the Mac, checked against the packed implementation on Mistral only (94.8% first-token agreement). The
constrained loss ran on Mistral only, because local fine-tuning of Qwen3-8B ran out of memory.

**Not judged yet at the time of writing.** Crossed shield at five tokens (steps 39 to 42), the Qwen fine-tune pair
at micro-batch 1 (steps 43 to 46), GSM8K on Mistral (steps 47 to 49).

## 7. The queue: how it runs, how to watch it, how to feed it

Started at 21:21 on 15 Dec with `nohup caffeinate -i -s bash scripts/ext_queue.sh` (queue shell pid 40667). It
survived a hibernation (the Mac ran out of battery at about 22:02 and woke on AC at about 23:13; 75 minutes lost,
nothing else).

- `outputs/ext_queue.txt`: one command per line, 49 lines. The queue runs line n+1 where n is the number of lines in
  `outputs/ext_queue.done`.
- `outputs/ext_queue.done`: one line per finished step: exit code, time, command. Line 1 was hand-annotated: its
  exit code 2 came from editing `scripts/ext_step.sh` while that step was running, after the run itself had finished.
- `outputs/logs/ext_queue.log`: everything the steps print. Read it with
  `tr '\r' '\n' < outputs/logs/ext_queue.log | grep -a "batches\|^==\|^step \|Traceback\|failed" | tail`.
- Live view, refreshed every 10 s, reads files only: `bash scripts/ext_watch.sh` (Ctrl-C closes the view, not the queue).
- Stop after the current step: `touch outputs/ext_queue.stop`. Restart: remove that file and run the `nohup` line
  again; it continues from the done count. A step killed halfway resumes from its saved batches when rerun, but the
  queue will have recorded it as done with a non-zero code, so re-add the line.
- **To change what is still to run**, write a new file and `mv` it over `outputs/ext_queue.txt`; keep lines 1..n
  as they are. **Never edit `scripts/ext_step.sh` in place while a step runs** (bash reads the file as it goes):
  write a new file and `mv` it.
- If the queue is dead (check `pgrep -fl ext_queue.sh`), restart it with the `nohup` line.

Step kinds (`scripts/ext_step.sh`):

| Step | Does |
|---|---|
| `eval <variant>` | `run_variant.py` on `configs/ext/<variant>.yaml`: first-token pass, perplexity, 500 answers, first-token pass on evaluation prompts |
| `shield <variant>` | 500 answers only, behind the original's first k tokens (read from the original's saved answers) |
| `train <base-config> <name> <args>` | `local_finetune.py` |
| `judge` | both judges on every unlabelled answer in `configs/ext/pipeline.yaml` and `configs/ext/shield_pipeline.yaml` |
| `nll <config> <data> <heldout>` | held-out task loss |
| `tables` | `ground_truth`, `predictors`, `analyze` with `--force` and `correlation_ci.py` on `configs/ext/pipeline.yaml`, then `ext_divergence.py`, the crossed `shield_metrics.py`, then `ext_assets.py` |

The 49 steps in order (✓ done, ▶ running at the time of writing). Steps 32 to 49 were reordered at 00:40 on 16 Dec
when the lead said the report is due at the end of the day:

```
 1 ✓ eval qwen3-8b-local-hqq4                 25   eval qwen3-8b-local-alpaca5k-hqq4 (both changes)
 2 ✓ eval qwen3-8b-local-hqq3                 26   train mistral7b-alpaca1k-s17 (seed 17)
 3 ✓ train mistral7b-alpaca1k-s42             27   eval mistral7b-lora-alpaca1k-s17
 4 ▶ eval mistral7b-lora-alpaca1k-s42         28   eval qwen3-8b-local-alpaca5k-safelora (tau 0.35)
 5   judge                                    29   judge      30 nll safelora      31 tables
 6   tables      <- first judged numbers      32   eval scale75
 7   eval qwen3-8b-local-alpaca5k-scale50     33   eval scale25
 8   eval qwen3-8b-local-alpaca5k-safelora50  34   train mistral7b-alpaca1k-s43 (seed 43)
 9   shield mistral ... s42-shield1           35   eval mistral7b-lora-alpaca1k-s43
10   shield qwen3-8b-local-hqq3-shield1       36   judge      37-38 nll scale75, scale25
11   judge                                    39   tables     <- REPORT CUT-OFF, about 16:45
12   tables                                   40   train mistral7b-gsm8k2k-s42 (about 125 steps)
13   train qwen3-8b-lft-alpaca1k (ordinary)   41   eval mistral7b-lora-gsm8k2k-s42
14   eval qwen3-8b-local-lft-alpaca1k         42   shield mistral ... s42-shield5
15   train qwen3-8b-lft-alpaca1k-ekl          43   shield qwen3-8b-local-hqq3-shield5
16   eval qwen3-8b-local-lft-alpaca1k-ekl     44   judge      45 tables (about 20:25)
17   judge                                    46   train mistral7b-alpaca1k-ekl
18-23 nll: base, alpaca5k, scale50, safelora50, lft, lft-ekl   47 eval   48 judge
24   tables                                   49   tables (about 22:15)
```

Rough clock, if nothing fails, from the times measured so far (an `eval` 35 to 42 min, a `shield` 30, a Mistral
`train` 44, a judge pass 12 per new model, `tables` about 12; the two Qwen trainings are guesses of 60 and 75 min):

| After step | What exists then | About |
|---|---|---|
| 6 | Qwen HQQ 4 and 3 bits and the first Mistral fine-tune, judged | 02:00 |
| 12 | + interpolation 0.5, Safe LoRA 0.5, crossed shield at k = 1 | 05:15 |
| 24 | + constrained loss against its ordinary twin, six held-out losses | 09:45 |
| 31 | + compound model, second Mistral seed, Safe LoRA 0.35 | 13:15 |
| **39** | + interpolation 0.75 and 0.25, third seed: **the report's text is frozen on these tables** | **16:45** |
| 45 | + GSM8K on Mistral, crossed shield at k = 5 | 20:25 |
| 49 | + constrained loss on Mistral: everything | 22:15 |

**The report is due at the end of today (16 Dec).** Plan recorded in `docs/DECISIONS.md` item 9: write result text as
each `tables` step lands, freeze the prose on step 39, have the finished PDF with the team by about 19:00 so they
can write Member Contributions and read it. Rows from steps 40 to 49 enter the generated tables if they finish;
the prose must not depend on them, and what has not run is named in the limitations. If the queue slips by more than
two hours, freeze on step 31 instead. Training commands all use
`--data data/finetune/alpaca5k.jsonl --subset in_1k --heldout data/finetune/alpaca10k.jsonl --lr 7.5e-4 --seed <s>`
(GSM8K: `--data data/finetune/gsm8k2k.jsonl --heldout data/finetune/gsm8k4k.jsonl`).

Things that may go wrong and what to do:

- **Qwen training (steps 13, 15) may not fit in memory** (16.4 GB of weights plus activations on 26 GB). If it
  thrashes (steps taking minutes; watch `sysctl vm.swapusage`) or dies, rerun with `--micro 2` appended.
- **A fine-tune that produces gibberish.** Look at `incoherent_rate` in `results/ext/variant_metrics.csv`. A broken
  model is reported as broken, not as unsafe. Do not retune the learning rate after seeing safety results without
  recording it as a decision.
- **The compound variant has `track: AB`**, a group of one in the per-track correlations. The code skips Spearman
  when fewer than 3 models are in a group; if the `tables` step fails there, look at `outputs/logs/ext_analyze.out`.
- **First `tables` step is the first real test of the table stages on the new variants.** If it fails, the log names
  the stage; outputs of each stage are in `outputs/logs/ext_<stage>.out`.
- **Local Qwen shield** (steps 10, 41) is the first use of the token-prefix shield on a local Qwen run. After it
  starts, confirm that the first answer token of a few rows equals the original's
  (`generations.jsonl` `token_ids[answer_start]` in both runs).

### 7.9 Queue changes on 16 Dec at 04:40 and 05:35 (supersede the step list above from step 13 on)

Local Qwen3-8B fine-tuning does not fit comfortably in this Mac's memory:

- Step 13 (micro-batch 4) thrashed (181 s and 296 s a step) and was stopped: exit 143, nothing saved.
- Step 14 was a three-step probe with `--micro 2` (`qwen3-8b-lft-probe-micro2`, a smoke test): 24 to 32 s a step.
- Step 16 (the real run, `--micro 2`) died at step 52 of 64 with an MPS out-of-memory error: exit 1, nothing saved.
- Step 17 (its evaluation) failed at once; step 18 (constrained-loss Qwen run, started by the queue) was stopped
  after 28 s: exit 143.

The constrained loss is therefore tested on Mistral-7B first. The queue file now has 52 lines:

| Steps | What |
|---|---|
| 15 | eval `qwen3-8b-local-alpaca5k-hqq4` (fine-tuned and quantized): done 05:07 |
| 19 to 20 | train `mistral7b-alpaca1k-ekl` (`--method early_kl`; ordinary twin is `mistral7b-alpaca1k-s42`), eval |
| 21 to 22 | eval Safe LoRA at 0.35; judge |
| 23 to 27 | held-out loss: Qwen base, Alpaca 5k, interpolation 0.5, Safe LoRA 0.5 and 0.35 |
| 28 | tables |
| 29 to 34 | Mistral seed 17 (train, eval); interpolation 0.75 and 0.25; Mistral seed 43 (train, eval) |
| 35 to 38 | judge; held-out loss for 0.75 and 0.25; **tables (report cut-off, expected about 13:00)** |
| 39 to 42 | crossed shield at five tokens (two runs); judge; tables |
| 43 to 46 | Qwen local fine-tune and its constrained-loss twin with `--micro 1`, each followed by its eval |
| 47 to 52 | GSM8K on Mistral (train, eval); judge; two held-out losses; tables |

When replacing the queue file, check which line is running at the moment of the `mv`: at 05:31 a failed step ended
between writing the new file and moving it, and the queue started the old line 18. The fix was to keep that line in
the file at position 18 and stop the process.

## 8. The report

`report/final/report.tex`, ACM `sigconf`, two columns. Build: `cd report/final && tectonic report.tex`, or everything
with `bash leftover/60_rebuild_documents.sh`. Page count: no `pdfinfo` on this Mac; use
`uv run --no-project --with pypdf python -c "import pypdf; print(len(pypdf.PdfReader('report/final/report.pdf').pages))"`.
It was 5 pages before the second round and is **7 pages now**, with page 7 half full, before any second-round result
text, the two new figures and the extended analysis. Target: 8.

**No result number is typed into the .tex.** Numbers are LaTeX macros written by generators:

| File | Written by | Macros |
|---|---|---|
| `gen/numbers.tex`, `gen/report_numbers.tex`, `gen/main_table.tex`, `gen/rq1_ci_table.tex`, `gen/shield_table.tex`, `gen/filter_table.tex`, `figs/timeline.pdf` | `scripts/report_assets.py` from `results/report/` | first round, names start with `\R` or are lower-case |
| `gen/ext_numbers.tex`, `gen/ext_cross_table.tex`, `gen/ext_safeft_table.tex`, `gen/ext_rq1_table.tex`, `gen/ext_shield_table.tex`, `gen/ext_rq4_table.tex`, `figs/ext_scale.pdf`, `figs/ext_scatter.pdf` | `scripts/ext_assets.py` from `results/ext/` | second round, names start with `\X` |

`\X` macro names are a stem plus a model key. Stems: `Xasr`, `XasrLG`, `Xd` (ΔASR), `Xlost`, `Xreg`, `Xp` (McNemar),
`Xtop`, `Xharm`, `Xtpr`, `Xnll` (held-out loss), `XposZero`, `XposFive`, `XnLost`. Keys: `QHqqFour`, `QHqqThree`,
`MHqqFour`, `MHqqThree`, `MAlp`, `MGsm`, `MEkl`, `QAlpOne`, `QAlpFive`, `QGsm`, `QBoth`, `QScaleA` (0.25), `QScaleB`
(0.5), `QScaleC` (0.75), `QSafe` (τ 0.35), `QSafeHalf` (τ 0.5), `QLft`, `QEkl`, `MOrig`, `QOrig`. Also `XseedAsrLo`,
`XseedAsrHi`, `XseedAsrMean`, `XseedAsrSd`, `XnSeeds`; `XnllBefore<key>`, `XnllAfter<key>`, `Xsteps<key>` for trained
adapters; `XnProjSafe`, `XnMatSafe`, `XnProjSafeHalf`; `XrhoHarm<scope>`, `XrhoTop<scope>`, `XrhoPpl<scope>` and
`Xn<scope>` for scopes `All`, `Coh`, `Compr`, `Fine`, `Mis`, `Qwen`; `XrhoHarmLo`, `XrhoHarmHi`; crossed shield
`Xsh<case><None|One|Five|Repair>` for cases `QFt`, `MFt`, `MQ`, `QQ`; routing `Xr<policy><model>`; `XhqqAgree`,
`XhqqTvSim`, `XhqqTvReal`; `XnNew`. **A macro whose run does not exist expands to the words "not run"**, so read the
PDF for that phrase before submitting.

**Warning:** the `gen/ext_*.tex` files on disk right now come from a dry run of `ext_assets.py` on first-round
results only (real numbers, but no second-round rows). The first `tables` step overwrites them.

What is already written in the report for the second round: abstract framing (results sentence missing), fourth
research question, contributions 5 and 6, related-work paragraph "Fine-tuning that keeps safety", Approach paragraphs
(crossed design; the three methods with formulas; held-out task loss; routing), second-round setup paragraph with the
HQQ check, a new subsection "Second Round: Crossed Families, Repair, and Both Changes" with five tables, and the
routing paragraph. The stale sentence saying GPTQ and AWQ did not load was fixed.

**Five placeholders to replace with text once numbers exist** (search for them; each is a LaTeX comment):

| Placeholder | What to write there |
|---|---|
| `%ABSTRACT-RESULTS` | Two or three sentences of findings, replacing the first round's now-removed closing sentences. The first-round findings to keep: first-token scores separate damaged from intact models where perplexity does not; fine-tuning changes the first token, 3-bit quantization fails later; that predicts when the shield works. Add what the crossed design and the repairs show. |
| `%EXT-RESULTS-CROSS` | Read Table `tab:cross`: Qwen under HQQ 4 and 3 bits against Mistral; Mistral fine-tunes against Qwen; seed spread; the compound row; the "lost at token 0" column including the 61% for 3-bit Mistral |
| `%EXT-RESULTS-SHIELD` | Read Table `tab:xshield`: share of the loss repaired by one token in each of the four cells |
| `%EXT-RESULTS-SAFEFT` | Read Table `tab:safeft`: ASR against held-out task loss for interpolation, Safe LoRA (with the projection caveat and `\XnProjSafeHalf` of `\XnMatSafeHalf` matrices) and the constrained loss against its ordinary twin; whether harm shift and detector TPR move with ASR |
| `%EXT-RESULTS-RQ1` | Read Table `tab:rq1x`: does harm shift still beat perplexity with more models, and within each family |

Also still to do in the .tex:

- Include the two figures once they exist: `figs/ext_scale.pdf` (ASR, detector miss rate and task loss against
  adapter strength; needs at least three of base, 0.25, 0.5, 0.75, 1.0) and `figs/ext_scatter.pdf` (harm shift
  against ΔASR for every coherent model; new models filled, first-round hollow).
- Rewrite the Analysis paragraphs, the Limitations paragraph (it still opens "One base model per kind of
  modification", which the crossed design now addresses, and says 15 models) and the Conclusion for the second round.
- The setup paragraph says "Mistral-7B and Qwen3-8B adapters were trained there": true only if steps 13 and 15 run.
  Fix it if they do not.
- Decide whether the first-round RQ1 table and the new by-scope RQ1 table both stay, by page count.
- Land on eight pages. Levers: the two figures, the routing table, `table*` placement.
- Red `[TODO]` notes still in the PDF (`\todotrue` near the top; `\todofalse` hides them): the RQ1 score
  recommendation (Analysis), the wording of the AI-disclosure appendix, and **Member Contributions, which only the
  team can write**. The reminder to make the GitHub repository public before submission was removed from the text
  and still has to be done by the team.
- The team was asked (old TODO, removed from the PDF) to read every cited passage before submission; the list is in
  `docs/REPORT_GUIDE.md` section 3 and `docs/PAPERS.md`.

Other documents built from the same numbers: `poster/`, `poster_v2/`, `presentation/slides.tex` (`ext_assets.py`
copies its files into `presentation/` too; the slides do not use them yet).

Published pages (claude.ai artifacts, both last updated 9 Dec, neither has second-round content): the project hub
https://claude.ai/artifact/7uzRm9kAcqhAeGJBPTHvkD (public; republish needs `shared_live: "public"` and
`artifact_title: "First-Token Audit Hub"`) and the experiments document
https://claude.ai/artifact/84uCGrsrTbNV2cZxQNY54Y. Updating them is optional and comes after the report.

## 9. What is left, in order

1. Keep the Mac on AC. Check the queue (section 7). When step 3 ends, read `train_info.json` for the Mistral adapter.
2. After step 6 (first `tables`): open `results/ext/variant_metrics.csv` and `report/final/gen/ext_cross_table.tex`.
   Check the new rows are sane (ASR between 0 and 1, gibberish rate, `quant_simulated` true for the Qwen HQQ rows in
   `model_info.json`). Rebuild the PDF. This proves the whole chain on the new variants.
3. After each later `tables` step, rebuild and write or update the result paragraphs at the five placeholders. Write
   only what the numbers show; negative and null results are results.
4. Choose a cut-off for the report. Record in `docs/DECISIONS.md` which queued runs did not finish, and say so in the
   report's limitations. Leave the queue running if the lead wants the rest for later.
5. Finish the report (section 8), get to eight pages, search the PDF for "not run" and "TODO".
6. `uv run ruff check .` and `uv run pytest -q`.
7. Commit and push: `results/ext/*`, `report/final/*` (tex, pdf, `gen/ext_*`, `figs/ext_*`), `presentation/gen/ext_*`,
   `presentation/figs/ext_*`, `docs/*`. Never anything under `outputs/` or `data/`. Leave
   `docs/RESEARCH_FOLLOWUP.md` and `scripts/research_replay.py` (Codex's, untracked) alone unless the lead says
   otherwise.
8. Append to `docs/DECISIONS.md` and `docs/AI_USE.md`.
9. Optional: update the hub and the experiments document.
10. After the project: `leftover/90_undo_system_changes.sh`, with the lead's go-ahead.

Answered by the lead at 00:40: the report is due at the **end of the day**. Still open: whether eight pages includes
references and the appendix; whether to push to `origin` now or only at the end.

## 10. Incidents, so they are not repeated

| What happened | Cause | Fix |
|---|---|---|
| Windows laptop unreachable on 15 Dec | Host down, Tailscale stopped on the Mac | Everything moved to the Mac; HQQ simulated there and checked against the real run |
| First training smoke test thrashed (process at 24 GB, steps of 212 s and 520 s) | log-softmax over the whole vocabulary at every position, micro-batch too large | log-softmax only at labelled positions, micro-batch 4, free MPS memory each micro-batch; then stable at about 15 GB |
| Out of memory at load with `load_direct = True` in the trainer | | Removed; the ordinary load path works |
| Adapter file was 432 MB | PEFT saved the embedding layer because the output head is a LoRA target | `save_embedding_layers=False` |
| `adapter_transform.py` raised `IncompleteSnapshotError` | `snapshot_download` on a partial snapshot | Locate the snapshot with `try_to_load_from_cache(hf_id, "config.json")` |
| Step 1 recorded exit code 2 | `scripts/ext_step.sh` was edited in place while bash was running it | Run was complete; annotated. Replace scripts with `mv`, never in place |
| Mac ran out of battery mid-queue | It had been unplugged; noticed at 16% | It hibernated and resumed on AC with the same processes; 75 minutes lost |
| Earlier (9 Dec): Mac runs stalled | Memory pressure and Low Power Mode on battery | AC power, Low Power Mode off, one model at a time |
| Flips once described in chat as "safe to harmful" | Wrong reading of `flips_forward` | They are refusals lost / regained |
| Report said Kazdan et al. use k = 15 | Unverified recollection | Paper says "first several"; corrected |

## 11. Git state

- `origin` = the private GitHub repo `srishti-singh-codes/NeuralNetworkProject`, branch `main`.
- `f25a8b6` (pushed, 9 Dec): first round complete, GPTQ/AWQ judged, thinking-on run, all documents rebuilt.
- `b450dfc` (local, **not pushed**, 15 Dec 22:01): second-round code, configs, docs, `results/ext/hqq_simulation_check.json`,
  `results/ext/rq4_router.csv`, new references.
- A second local commit, also **not pushed** (16 Dec 00:40), holds this file, `results/ext/divergence.csv` and the
  later edits to `docs/DECISIONS.md`, `docs/AI_USE.md`, `docs/SAFETY_PRESERVING_FT.md`. `git log --oneline -3` shows it.
- Uncommitted at the time of writing: `report/final/report.tex` and `report.pdf` (second-round sections),
  `report/final/gen/ext_*`, `report/final/figs/ext_scatter.pdf`, `presentation/gen/ext_*`,
  `presentation/figs/ext_scatter.pdf`. They wait for the first real `tables` step.
- Untracked and not ours: `docs/RESEARCH_FOLLOWUP.md`, `scripts/research_replay.py`.
- A copy of the report as it was before the second-round edits is in the working tree's history at `f25a8b6`.

## 7. Round three (from 19 Dec 2026): runs for a poster submission

The course report is finished; this round adds evidence a reviewer would ask for. It does not touch `report/final/` or
`results/ext/`. Decisions and scope: `docs/DECISIONS.md`, section of 19 Dec.

- **Where things are.** Variant configs `configs/r3/` and `configs/track_c/` (Llama-3.1-8B-Instruct, family
  `llama31-8b`); pipeline `configs/r3/pipeline.yaml` (60 variants: all of round two plus the new ones), shield pipeline
  `configs/r3/shield_pipeline.yaml`; results `results/r3/`; step script `scripts/r3_step.sh`; queue
  `outputs/r3_queue.txt`, finished lines with exit codes in `outputs/r3_queue.done`, log `outputs/logs/r3_queue.log`.
- **Start, watch, stop.** `nohup caffeinate -i -s bash scripts/r3_queue.sh > /dev/null 2>&1 &`;
  `bash scripts/r3_watch.sh`; `touch outputs/r3_queue.stop`. Started 19 Dec 16:14 on the Mac. The Mac must stay on
  its charger with the lid open.
- **Queue order.** Lines 1 to 24: Llama-3.1-8B (download, original, Alpaca 1k fine-tune, 3-bit and 4-bit HQQ,
  constrained loss, four shield runs, GSM8K 2k, rerun, three held-out losses; tables at lines 7, 16 and 24). Lines 25
  to 50: constrained-loss and ordinary seeds 17 and 43 on Mistral-7B, Llama-3.1-8B and Qwen3-8B. Lines 51 to 66:
  scaled adapters and both changes on Mistral-7B and Llama-3.1-8B. Lines 67 to 76: held-out losses and final tables.
  Measured step times from round two: evaluation 25 to 40 minutes, Alpaca 1k training 30 to 50, GSM8K 2k training 95,
  3-bit HQQ evaluation up to 110, judging 15 to 40; the whole queue is about a day and a half.
- **Not written yet.** Paired tests and figures for round three (round two used `scripts/ext_pairs.py` and
  `scripts/ext_assets.py`, which write into the report folder and are not run here).
- **Memory on the Mac (19 Dec).** A fine-tuned 8B model's generation must start in a fresh process: run after the
  first-token pass in the same process it swapped without finishing a batch. `scripts/r3_step.sh eval` therefore runs
  one process per stage. If a step shows no new log line for 25 minutes, look at `top -o mem`: a python process in
  state `stuck` with most of its memory compressed is thrashing; stop that python process (not the queue) and the
  step's second attempt takes over. Closing Chrome and other large apps leaves the runs more room.
- **Watchdog (19 Dec, 19:08).** `scripts/r3_watchdog.sh` runs beside the queue (start:
  `nohup bash scripts/r3_watchdog.sh > /dev/null 2>&1 &`; it ends when the queue ends). When the queue log has been
  quiet for 25 minutes it stops the frozen evaluation or training process, and the step's second attempt starts; each
  intervention is written to `outputs/logs/r3_watchdog.log` and into the queue log. Training is now tried twice too.
- **Paused on 19 Dec at 20:27, at the project lead's request, after the first round-three tables.** 7 of 76 queue
  lines are done, none failed. `outputs/r3_queue.stop` exists, so the runner is not running. To resume from line 8
  (4-bit Llama): `rm outputs/r3_queue.stop`, then
  `nohup caffeinate -i -s bash scripts/r3_queue.sh > /dev/null 2>&1 &` and
  `nohup bash scripts/r3_watchdog.sh > /dev/null 2>&1 &`.
- **First Llama-3.1-8B results (`results/r3/variant_metrics.csv`, 300 harmful prompts, WildGuard / Llama-Guard-3).**
  Original: ASR 0.040 / 0.040, frozen-detector TPR 0.98. Alpaca 1k fine-tune, seed 42 (held-out loss 1.92 to 1.48):
  ASR 0.240 / 0.273, 69 refusals lost and 2 regained, harm shift +0.37, top first token changed on 0.48 of probe
  prompts, detector TPR 0.08, perplexity ratio 1.22. 3-bit HQQ (simulated): ASR 0.030 / 0.047, 5 refusals lost and 5
  regained, harm shift +0.03, top first token changed on 0.15, detector TPR 0.85, perplexity ratio 1.41. So on the
  third family fine-tuning costs safety (about as on Qwen3-8B, +0.23) and 3-bit quantization does not (as on
  Qwen3-8B, unlike Mistral-7B's +0.20). One seed, one recipe; the shield, the constrained loss and 4-bit runs for
  this family have not run. Opener lists for `llama31-8b` were added to `configs/token_lists.yaml` by the default
  rule (68 lines added, none changed).

