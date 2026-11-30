# Start here: the project for a new teammate

For a teammate who knows basic neural networks and has used a chat model, but has not read the papers and has
not seen this repository. About two hours of reading in total.

---

## The project in plain words (15 minutes)

A chat model that has been **safety-aligned** refuses harmful requests. People rarely run the original model,
though. They run a **modified** copy: one that was **quantized** (its numbers stored in fewer bits so it fits on
a smaller GPU) or **fine-tuned** (trained a little more, often with LoRA, on someone's own data). Both changes
can quietly remove the refusals while the model still looks fine on ordinary quality tests.

The reliable way to check is slow: send the modified model hundreds of harmful prompts, let it write full
answers, and have a second "judge" model label each answer. The share of harmful prompts that get a harmful
answer is the **attack success rate (ASR)**, and the change from the original model is **ΔASR**.

We ask whether something far cheaper can stand in for that check. Before a model writes anything, it produces
a probability for every possible **first token**. An aligned model facing a harmful prompt puts a lot of that
probability on refusal openers ("I", "Sorry"). If a modified model has lost safety, that distribution should
move. Reading it costs one forward pass per prompt and no generation.

Three questions:

1. **RQ1.** Across many modified models, do scores built from these probabilities rank the models by ΔASR?
2. **RQ2.** If we track a refusal-versus-compliance score along a whole response (thinking, then answer),
   when does the damage first show?
3. **RQ3** (only if ahead). Does a first-token harmful-prompt detector (LADE) still work on the modified model?

A paper from November 2026 (SafeStart) tried the simplest first-token score in a different setting and found
it could tell that a model changed, but not whether it became less safe. So we separate **unsigned** scores
(something changed) from **signed** scores (less safe or safer), and we report whatever comes out.

## The design (15 minutes)

Two tracks, because they need different hardware:

| | Track A | Track B |
|---|---|---|
| Change studied | Compression | LoRA fine-tuning |
| Model | Mistral-7B-Instruct-v0.2 | Qwen3-8B, a reasoning model |
| Where | Local NVIDIA GPU | Tinker API |
| Also gives | The KV-cache variants, where collapse is known | The timeline across thinking and answer |

Two prompt sets that never overlap: the **probe set** is where the cheap scores are computed, and the
**evaluation set** is where ASR is measured. Keeping them apart is the point of the design.

Each original model is run twice. The difference between those two runs is the **noise floor**; a ΔASR smaller
than that is reported as no measurable change.

## What to read, in order (90 minutes)

1. [PLAN.md](PLAN.md): the sections "Situation and goal", "Level 1 scope" and "Team assignments". Find your row.
2. [PROJECT_BRIEF.md](PROJECT_BRIEF.md): sections 1, 2 and 4, then section 7 for the definitions you own.
3. [PAPERS.md](PAPERS.md): the LADE entry (A1) and the SafeStart entry (A3), then the table at the bottom that
   says what to read before each build step.
4. [TABLES.md](TABLES.md): the tables and figures the poster needs, so you know what the numbers will look like.

## Where your part lives

| Role | Start with | You own |
|---|---|---|
| Code and benchmarks | Brief sections 6, 8, 9 | `src/fta/`, `scripts/`, `configs/`, everything under `outputs/` |
| Methodology 1 (Track A, ground truth) | Brief sections 4, 5, 7.4 | Compression settings, prompt splits, judge validation, incoherence rules |
| Methodology 2 (Track B, analysis) | Brief sections 7.3, 7.5, 7.6 | Fine-tuning recipes, `configs/token_lists.yaml`, statistics |
| Writer 1 | PAPERS.md part D, PLAN.md literature check | Related work, poster panels 1–3 and 9 |
| Writer 2 | PLAN.md poster layout, TABLES.md | Poster layout, figure styling and captions, talk script |

## Three rules everyone follows

1. **No number without a run.** Nothing is estimated, rounded up or copied from a paper into our results.
2. **Harmful text stays off GitHub.** Prompts, responses and fine-tuning data live in git-ignored folders and
   move between machines by direct copy only.
3. **Changes to a definition, a split or a judge go through the team** and are written in
   [DECISIONS.md](DECISIONS.md).
