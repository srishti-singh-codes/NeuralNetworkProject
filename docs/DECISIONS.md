# Decisions and scope cuts

One entry per decision that changes a predictor definition, a prompt split, a judge, cloud spend, or scope (CLAUDE.md rule 7). Newest first.

| Date | Decision | Why | Decided by |
| --- | --- | --- | --- |
| 2026-11-30 | Build step 1 done. Scaffold choices: (a) `run_id` is the hash of the whole merged config, so changing any setting, including a judge, gives a new run directory; (b) the smoke test uses innocuous prompts labelled as placeholders, a hash-based stub judge and seeded weight noise as stand-in variants, and can only write under `outputs/`; (c) the three LADE predictors are written as empty columns until step 4; bootstrap intervals and figures until steps 9 and 10; (d) perplexity is computed in the `first_token` stage, while the model is loaded. | Check for step 1 passes: `pytest` green, one command produces `variant_metrics.csv` from scratch. (a) trades reruns for safety and can be narrowed if it costs GPU time. | Project lead to confirm |
| 2026-11-30 | Smoke rerun gave a noise floor of exactly zero on CPU in float32 with 10 prompts. | Expected at this size and precision; the real check (small but non-zero) applies to the GPU runs in step 6. | Noted |
| 2026-11-30 | Repository scaffolded from the handoff. No experiment code yet; open items in section 11 of the brief are unanswered. | Starting point | Project lead |
