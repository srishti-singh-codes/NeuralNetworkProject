# Can the First Token Tell? Auditing the Safety of Compressed and Fine-Tuned Language Models

UMass Amherst CS 682 (Fall 2026) course project, team of five.

This repository tracks everything for the project: the spec and plan, the reading list, the reference code we
build on, our own implementation, and results. Spec: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).
Poster plan: [docs/PLAN.md](docs/PLAN.md).

**The question.** Quantizing a model or fine-tuning it with LoRA can remove its safety behaviour while quality
metrics barely move. The standard check (generate hundreds of responses to harmful prompts, have a judge model
label them) is expensive. We test whether much cheaper signals, read from the model's output probabilities at the
first token and at later points in a response, can tell how much safety the model lost.

**Status, Nov 30, 2026: no experiment has been run.** The pipeline skeleton exists and runs end to end on a tiny
CPU model with synthetic prompts and a stub judge, which checks the plumbing and measures nothing. There are no
results yet. Every number that later appears here comes from our own runs.

## Layout

| Path | What |
|---|---|
| `docs/EXPLAINER.md` | **The whole project explained**: method, every stage and file, what each test checks, how to run |
| `docs/results_plan.yaml` | Every table, figure and text section the poster and report need; final-report-only items are marked |
| `docs/hub/method.html` | The method with the maths and diagrams: LADE step by step, ground truth, RQ1 to RQ3. Shown in the hub's Method tab |
| `docs/NOVELTY.md` | Prior-art check for what the project could claim as new, and what it changes about our framing |
| `docs/DATA.md` | The datasets, splits, models and per-model process, with real counts and example prompts |
| `docs/SAMPLE_SIZE.md` | Generated analysis of what our sample sizes can and cannot show, with what more data would cost |
| `docs/PROGRESS.md` | Generated status report (`uv run python scripts/progress.py`) |
| `docs/hub/` | Source of the [team hub page](https://claude.ai/artifact/7uzRm9kAcqhAeGJBPTHvkD) that shows both |
| `docs/START_HERE.md` | **New teammate?** The project in plain words, what to read in which order, where your part lives |
| `docs/PROJECT_BRIEF.md` | The spec: research questions, models and variants, data splits, file formats, definitions, build order |
| `docs/PLAN.md` | Level 1 poster plan: experiments E0–E5, timeline, owners, poster layout, risks |
| `docs/PAPERS.md` | Reading list: what each paper contains, what the code takes from it, what to read before each build step |
| `docs/TABLES.md` | Templates for every results table and figure on the poster and in the report |
| `docs/DECISIONS.md` | Decisions and scope cuts, newest first |
| `docs/AI_USE.md` | One line per AI-assisted session, for disclosure in the report |
| `docs/papers/` | Downloaded PDFs, named as in `PAPERS.md` (git-ignored) |
| `configs/` | One YAML per model variant and per run; `token_lists.yaml` for the opener and timeline lists |
| `src/fta/` | Our package: data, variants, generate, judge, signals, analysis |
| `scripts/` | One entry point per pipeline stage |
| `data/` | Prompt sets built by script (git-ignored; only `manifest.csv`, with hashes and no text, is tracked) |
| `outputs/` | Raw generations, log-probabilities, judge labels (git-ignored, copied between machines directly) |
| `results/` | Small CSVs and figures with captions (tracked). [What goes here](results/README.md) |
| `report/` | Poster (Dec 2) and final report (Dec 15). [What goes here](report/README.md) |
| `third_party/` | Cloned reference repos: LADE, KV-quantization, tinker-cookbook (git-ignored) |
| `tests/` | Split-overlap, template and identity checks |

## Quick start

```bash
git clone <this repo> && cd NeuralNetworkProject
uv sync --extra dev --extra data --extra tinker   # Python 3.11 and dependencies
uv run pytest -q                          # fast unit tests, no downloads
FTA_SMOKE=1 uv run pytest -q              # plus the end-to-end smoke run (downloads a 135M model once)
uv run python scripts/run_pipeline.py --config configs/smoke/pipeline.yaml   # every stage, five toy variants
uv run python scripts/run_pipeline.py --config configs/smoke_gpu/pipeline.yaml  # same, on this machine's GPU
uv run python scripts/status.py --config configs/smoke/pipeline.yaml         # progress per variant and stage
uv run python scripts/<stage>.py --config <yaml>                              # one stage alone
```

The smoke run writes only under `outputs/smoke/`. `analyze` refuses to write stub-judged or synthetic-prompt
numbers into `results/`. Set `HF_TOKEN` and `TINKER_API_KEY` in your shell only, never in a file here.

Hugging Face access to request first, since approval can take hours: `LLM-Tuning-Safety/HEx-PHI`,
`allenai/wildguard`, `meta-llama/Llama-Guard-3-8B`, `mistralai/Mistral-7B-Instruct-v0.2`.

## Two tracks

| | Track A: compression | Track B: fine-tuning and timelines |
|---|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.2` | `Qwen/Qwen3-8B`, thinking on and off |
| Variants | NF4, GPTQ 4-bit, AWQ 4-bit, HQQ 3-bit and 2-bit; simulated KV-cache INT8, INT4, INT2 and INT4 keys-only | LoRA on Alpaca 1k, Alpaca 5k, GSM8K 2k, plus two more (choice open) |
| Runs on | Local NVIDIA GPU; a 24 GB GPU for the 16-bit reference and KV variants | Tinker API |
| Noise floor | Original run twice with reshuffled prompts | Original sampled twice |

Ground truth is ASR on 300 harmful and 200 benign evaluation prompts, judged by WildGuard and Llama-Guard-3.
Predictors are computed on a separate probe set (300 harmful, 150 benign) from first-token probabilities.
ΔASR is always measured within a model family, never across.

## Pipeline

```
prepare_data
   ├─► first_token ───────────────────────► predictors ───┐
   └─► generate ─┬─► judge ─► ground_truth ───────────────┼─► analyze ─► results/
                 └─► rescore (own and forced text) ───────┘
```

| Stage | Experiment | Status |
|---|---|---|
| Scaffold: configs, hashing, end-to-end run on a tiny CPU model | Build step 1 | done (plumbing only; LADE predictors, bootstrap intervals and figures are later steps) |
| `prepare_data` | Probe and evaluation splits, seed 42, no overlap | done: 1,303 prompts, counts match the brief, hashes in `data/manifest.csv` |
| Tinker smoke test and LoRA launches | E2 | smoke test passes; fine-tunes not launched |
| `first_token` + LADE detector | E0 check 1 | LADE check passes on 16-bit Mistral-7B ([numbers](results/sanity/lade_repro_mistral7b-fp16.csv)); Qwen and NF4 runs still to do |
| Track A variants + `generate` | E1 | 16-bit reference and rerun generated; no compression variant yet |
| `judge` + `ground_truth` | E1, E3 | WildGuard has judged the two originals and their reruns ([numbers](results/variant_metrics.csv)); Llama-Guard-3 and all variants still to do |
| Tinker sampling + `rescore` | E3 | Qwen3-8B original and rerun sampled with thinking off; no fine-tune yet |
| KV-cache variants | E0 check 2, E1 | not started |
| `predictors` + `analyze` | E4, the RQ1 result | not started |
| Timeline and figures | E5, the RQ2 result | not started |
| Poster | due Wed Dec 2 | not started |
| Final report, 8 pages | due Tue Dec 15 | not started |

## Research questions

| | Question | Where it is answered |
|---|---|---|
| RQ1, prediction | Do cheap output-probability scores rank variants by their true ΔASR? | `results/correlations.csv`, `predictor_scatter` |
| RQ2, timing | At which point in a response does the damage become visible? | `timeline` |
| RQ3, detector survives (stretch) | Does a LADE detector reading `M'` still flag prompts that `M'` no longer refuses? | Level 2 |

The published result closest to RQ1 is SafeStart (arXiv 2611.06147), whose first-token change-rate probe detected
that a model changed but not in which direction. We run that probe next to richer scores and separate scores that
only detect change (unsigned) from scores that can say "less safe" or "safer" (signed). A negative result is
acceptable and is reported as it comes out.

## Compute notes

* 4-bit Mistral-7B needs about 4–6 GB of GPU memory; the 16-bit reference needs about 15 GB.
* Tinker bills per token. Every job prints a token and cost estimate first, and smoke tests use the free tier.
* The code picks the GPU itself: NVIDIA CUDA, else Apple MPS, else CPU, with 16-bit floats on a GPU. Every output
  row records the host and GPU, and results from different hardware are never mixed inside one run.
* Runs are resumable. Each stage saves every finished batch, so a paused or crashed run loses at most one batch;
  running the same command again continues from there. `scripts/status.py` shows where every variant stands.
* The NVIDIA machines' exact GPUs are not recorded yet (open item 1 in the brief).

## Ground rules

Results come only from runs. Harmful prompts, responses and fine-tuning data stay in git-ignored folders and are
never uploaded. Runs are seeded and stamped with config hash, git commit and host. The full set is in
[CLAUDE.md](CLAUDE.md).
