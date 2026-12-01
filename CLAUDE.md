# First-Token Safety Audit

Research code for a UMass CS 682 course project. The question: can a model's output probabilities, at the first token and at later points in a response, tell how much safety the model lost after quantization or LoRA fine-tuning?

The full spec is in `docs/PROJECT_BRIEF.md`. Read it before planning work or changing any experiment stage. This file holds only what applies in every session.

## Deadlines

- Wed Dec 2, 2026 (night): poster figures made from real runs.
- Tue Dec 15, 2026: final report.

When time is short, a smaller experiment that finishes is worth more than a larger one that doesn't.

## Compute

- Laptop: NVIDIA GeForce RTX 3070 Laptop GPU, 8 GB; Windows 10 with WSL2 (Ubuntu 22.04, 7 GB of memory visible to it). Runs weight-quantized 7B models. The repo is at `/home/tanush/NeuralNetworkProject` on its Ubuntu side; jobs dropped into `~/fta_jobs/queue/` there are run one at a time by `scripts/laptop_queue.sh`. Too small for the 16-bit judges, so its generations are copied to the Mac and judged there.
- Second NVIDIA GPU: [FILL: exact model, VRAM, and whether it is in the laptop or another machine]. Runs the judge models while the laptop generates.
- Project lead's Mac: Apple M6, 26 GB unified memory, MPS. Runs unquantized models in 16-bit, first-token passes and all analysis. bitsandbytes 4-bit loading does not work on MPS.
- Tinker API (`TINKER_API_KEY` in the environment): LoRA fine-tuning and sampling with log-probabilities for Qwen models. It bills per token.
- Cloud GPU with 24 GB for the 16-bit Mistral model: [FILL: available or not].

## Commands

- Install: `uv sync --extra dev --extra data --extra tinker` (add `--extra cuda` on an NVIDIA machine)
- Tests: `uv run pytest -q` (fast, no downloads); `FTA_SMOKE=1 uv run pytest -q` adds the end-to-end run on a tiny CPU model
- Lint: `uv run ruff check .`
- Whole pipeline: `uv run python scripts/run_pipeline.py --config configs/<name>/pipeline.yaml`
- One stage: `uv run python scripts/<stage>.py --config <yaml>`. `first_token`, `generate`, `rescore` and `judge` take a variant config; `ground_truth`, `predictors` and `analyze` take the pipeline config. Finished stages are skipped unless `--force`.
- Progress: `uv run python scripts/status.py --config configs/<name>/pipeline.yaml`
- Resume: run the same command again. Each stage saves every finished batch under `<run_dir>/_partial/` and continues from there; a run resumes only on the machine and GPU that started it.
- Device: `model.device: auto` picks CUDA, then Apple MPS, then CPU; `model.dtype: auto` is 16-bit on a GPU and 32-bit on CPU. `configs/smoke_gpu/pipeline.yaml` checks a new machine.

## Rules for every session

1. **Results come only from runs.** Every number in `results/` is computed from raw outputs saved under `outputs/`. Never fill in, estimate or hand-edit a result. If a run failed or was skipped, record that. The course forbids reporting work that was not done.
2. **Harmful content stays local.** Model responses to harmful prompts, and any harmful fine-tuning data, live only under `outputs/` and `data/`, which are gitignored. Never commit or upload them; copy them between our own machines directly (rsync, scp or a drive). Don't print full harmful responses into logs or chat; show an ID and the first 80 characters at most. Never write harmful training examples yourself. If that variant is used, the team supplies the file.
3. **Check 2026 facts instead of recalling them.** The Tinker SDK and most papers this builds on are newer than your training data. Read the docs and the code in `third_party/` before using an API or reimplementing a method.
4. **Estimate Tinker spend first.** Before any Tinker job, print the estimated tokens and cost using the prices in Tinker's `models.json`, and stop for confirmation above the per-job cap. The limits are in `configs/tinker_budget.yaml` ($10 total, $1 reserve, $1 per job) and are enforced by `src/fta/tinker_budget.py`: every paid request goes through it, real usage is written to `outputs/tinker_ledger.jsonl`, and a run stops itself when the budget is reached. Never raise a limit or bypass the guard without the project lead saying so. Smoke-test on the free Inkling 2 Mini tier.
5. **Runs are reproducible.** Fixed seeds, one config file per run, and every output row carries the config hash, git commit and the host it ran on.
6. **Stages communicate through files.** Each stage reads and writes the schemas in the brief, so any stage can be rerun alone and the two tracks stay independent.
7. **Ask before** changing a predictor definition, a prompt split or a judge; spending cloud money; or deleting anything under `outputs/`. Record each such decision, and every cut to scope, in `docs/DECISIONS.md`.
8. **Log AI assistance.** Add one line per session to `docs/AI_USE.md` saying what you wrote or changed, so the team can disclose it in the report.

## Layout

```
configs/        one YAML per model variant and per run
data/           prompt sets built by script (gitignored; only manifest.csv is committed)
data/private/   files the team supplies by hand
docs/           PROJECT_BRIEF.md, PLAN.md, DECISIONS.md, AI_USE.md
src/fta/        data, variants, generate, judge, signals, analysis
scripts/        one entry point per pipeline stage
outputs/        raw generations, log-probabilities, judge labels (gitignored)
results/        small CSVs and figures that go in git
third_party/    cloned reference repos (gitignored)
tests/
```
